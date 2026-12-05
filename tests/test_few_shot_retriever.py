import json

import numpy as np

from src.retrieval.few_shot_retriever import FewShotExample, FewShotRetriever, load_train_examples


class _KeywordEncoder:
    """Deterministic stub: one dimension per keyword, L2-normalised."""

    KEYWORDS = ["movie", "loan", "patient", "average"]

    def encode(self, texts):
        vecs = np.array(
            [[1.0 if k in t.lower() else 0.0 for k in self.KEYWORDS] for t in texts],
            dtype="float32",
        ) + 1e-6
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def _write_train(tmp_path, records):
    path = tmp_path / "train.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_load_filters_non_select_duplicates_and_evaluated_dbs(tmp_path):
    path = _write_train(tmp_path, [
        {"db_id": "movies", "question": "Top movie?", "evidence": "", "SQL": "SELECT 1"},
        {"db_id": "movies", "question": "Top movie?", "evidence": "", "SQL": "SELECT 2"},
        {"db_id": "movies", "question": "Delete all", "evidence": "", "SQL": "DELETE FROM t"},
        {"db_id": "movies", "question": "Empty sql", "evidence": "", "SQL": ""},
        {"db_id": "financial", "question": "Leaky loan question", "evidence": "", "SQL": "SELECT 3"},
        {"db_id": "bank", "question": "CTE question", "evidence": "e", "SQL": "WITH x AS (SELECT 1) SELECT * FROM x"},
    ])
    examples = load_train_examples(path, excluded_db_ids={"financial"})
    assert [e.question for e in examples] == ["Top movie?", "CTE question"]
    assert examples[0].sql == "SELECT 1"


def test_retrieve_returns_most_similar_examples():
    examples = [
        FewShotExample("a", "Which movie is most popular?", "", "SELECT m"),
        FewShotExample("b", "How many loan records?", "", "SELECT l"),
        FewShotExample("c", "Average age of patient", "", "SELECT p"),
    ]
    encoder = _KeywordEncoder()
    retriever = FewShotRetriever.build(examples, encoder)
    query = encoder.encode(["average loan amount"])[0]
    top = retriever.retrieve(query, k=2)
    assert {e.sql for e in top} == {"SELECT l", "SELECT p"}
    assert retriever.retrieve(query, k=0) == []


def test_save_load_roundtrip(tmp_path):
    examples = [FewShotExample("a", "movie question", "", "SELECT 1")]
    retriever = FewShotRetriever.build(examples, _KeywordEncoder())
    retriever.save(tmp_path)
    loaded = FewShotRetriever.load(tmp_path)
    assert loaded.index.ntotal == 1
    assert loaded.examples == examples


def test_prompt_pair_includes_evidence_when_present():
    with_ev = FewShotExample("a", "Q?", "x refers to col = 1", "SELECT 1")
    without_ev = FewShotExample("a", "Q?", "", "SELECT 1")
    assert with_ev.as_prompt_pair() == ("Q?\nExample evidence: x refers to col = 1", "SELECT 1")
    assert without_ev.as_prompt_pair() == ("Q?", "SELECT 1")
