"""
BIRD Loader (Section 3.2 "Dataset" / 3.4 "Data Preprocessing").

Loads the official BIRD-Bench dev-set JSON and filters it down to the three
selected enterprise-oriented databases (financial, department_store,
hospital_1), locating each database's SQLite file on disk.

Expected directory layout (download BIRD-Bench separately and unzip here):
    data/raw/bird/
        dev.json                              # or dev_tied_append.json, per BIRD release
        dev_databases/
            financial/financial.sqlite
            department_store/department_store.sqlite
            hospital_1/hospital_1.sqlite
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class BirdQuestion:
    question_id: int
    db_id: str
    question: str
    evidence: str
    gold_sql: str
    difficulty: str  # "simple" | "moderate" | "challenging"


class BirdLoader:
    def __init__(self, bird_root: Path, selected_db_names: list[str]):
        self.bird_root = Path(bird_root)
        self.selected_db_names = set(selected_db_names)

    def database_path(self, db_id: str) -> Path:
        return self.bird_root / "dev_databases" / db_id / f"{db_id}.sqlite"

    def load_questions(self, dev_json_filename: str = "dev.json") -> list[BirdQuestion]:
        path = self.bird_root / dev_json_filename
        if not path.exists():
            raise FileNotFoundError(
                f"BIRD dev file not found at {path}. Download BIRD-Bench and place it "
                f"under data/raw/bird/ as described in this module's docstring."
            )

        with open(path, "r", encoding="utf-8") as f:
            raw_records = json.load(f)

        questions = [
            BirdQuestion(
                question_id=r["question_id"],
                db_id=r["db_id"],
                question=r["question"],
                evidence=r.get("evidence", ""),
                gold_sql=r.get("SQL", r.get("query", "")),
                difficulty=r.get("difficulty", "unknown"),
            )
            for r in raw_records
            if r["db_id"] in self.selected_db_names
        ]

        missing_dbs = self.selected_db_names - {q.db_id for q in questions}
        if missing_dbs:
            raise ValueError(
                f"No questions found for selected databases: {missing_dbs}. "
                f"Check db_id spelling against the BIRD release you downloaded."
            )
        return questions
