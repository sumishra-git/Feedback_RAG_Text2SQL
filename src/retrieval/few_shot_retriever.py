"""
Few-shot example retriever (Section 3.10 "SQL Query Generator").

Selects in-context demonstrations from BIRD's official *training* split by
question similarity. BIRD's train and dev splits use disjoint databases, so
demonstrations are cross-domain by construction: they convey SQL idioms and
evidence-to-SQL mappings, while schema knowledge comes from the Schema
Retriever / Schema Linker. Evaluation questions are never used as
demonstrations, so no gold SQL from the evaluation set can leak into prompts.
"""
from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

_SQL_START = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)


class _Encoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


@dataclass
class FewShotExample:
    db_id: str
    question: str
    evidence: str
    sql: str

    def as_prompt_pair(self) -> tuple[str, str]:
        question = self.question
        if self.evidence:
            question = f"{question}\nExample evidence: {self.evidence}"
        return question, self.sql


def load_train_examples(train_path: Path, excluded_db_ids: set[str]) -> list[FewShotExample]:
    """Load usable (question, evidence, SQL) records from BIRD train.json."""
    with open(train_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    examples: list[FewShotExample] = []
    seen_questions: set[str] = set()
    for r in records:
        db_id = r.get("db_id", "")
        question = (r.get("question") or "").strip()
        sql = (r.get("SQL") or r.get("query") or "").strip()
        if db_id in excluded_db_ids or not question or not _SQL_START.match(sql):
            continue
        if question in seen_questions:
            continue
        seen_questions.add(question)
        examples.append(
            FewShotExample(
                db_id=db_id,
                question=question,
                evidence=(r.get("evidence") or "").strip(),
                sql=sql,
            )
        )
    return examples


class FewShotRetriever:
    INDEX_NAME = "few_shot_train"

    def __init__(self, index: faiss.Index, examples: list[FewShotExample]):
        assert index.ntotal == len(examples), "index/examples length mismatch"
        self.index = index
        self.examples = examples

    @classmethod
    def build(cls, examples: list[FewShotExample], encoder: _Encoder) -> "FewShotRetriever":
        embeddings = encoder.encode([e.question for e in examples]).astype("float32")
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        return cls(index, examples)

    def retrieve(self, question_embedding: np.ndarray, k: int) -> list[FewShotExample]:
        if k <= 0 or self.index.ntotal == 0:
            return []
        query = question_embedding.reshape(1, -1).astype("float32")
        _scores, indices = self.index.search(query, min(k, self.index.ntotal))
        return [self.examples[i] for i in indices[0] if i != -1]

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / f"{self.INDEX_NAME}.faiss"))
        with open(directory / f"{self.INDEX_NAME}.meta.pkl", "wb") as f:
            pickle.dump(self.examples, f)

    @classmethod
    def load(cls, directory: Path) -> "FewShotRetriever":
        directory = Path(directory)
        index = faiss.read_index(str(directory / f"{cls.INDEX_NAME}.faiss"))
        with open(directory / f"{cls.INDEX_NAME}.meta.pkl", "rb") as f:
            examples = pickle.load(f)
        return cls(index, examples)
