"""
Step 3b: Embed BIRD training questions with BGE-M3 and build the FAISS index
used for similarity-based few-shot example selection (Section 3.10).

Requires data/raw/bird/train.json. Only question/evidence/SQL are used, so
train_databases/ is not needed.

Usage:
    python scripts/03b_build_fewshot_index.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import settings
from src.embedding.bge_encoder import BgeEncoder
from src.retrieval.few_shot_retriever import FewShotRetriever, load_train_examples


def main() -> None:
    train_path = settings.few_shot_train_path
    if not train_path.exists():
        raise FileNotFoundError(f"BIRD train file not found at {train_path}")

    evaluated_dbs = {d["name"] for d in settings.selected_databases}
    examples = load_train_examples(train_path, excluded_db_ids=evaluated_dbs)
    db_counts = Counter(e.db_id for e in examples)
    print(f"[load] {len(examples)} usable training examples from {len(db_counts)} databases")
    overlap = evaluated_dbs & set(db_counts)
    print(f"[leakage check] evaluated databases present in demonstration pool: {sorted(overlap) or 'none'}")

    retriever = FewShotRetriever.build(examples, BgeEncoder())
    retriever.save(settings.faiss_index_dir)
    print(f"[ok] few-shot index: {retriever.index.ntotal} examples (dim={retriever.index.d}) "
          f"-> {settings.faiss_index_dir / (FewShotRetriever.INDEX_NAME + '.faiss')}")


if __name__ == "__main__":
    main()
