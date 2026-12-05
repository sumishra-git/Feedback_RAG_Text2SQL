"""
Step 1: Load the selected BIRD databases, extract schema metadata for every
table, and cache it to data/processed/schema/<db_id>.json.

Usage:
    python scripts/01_prepare_dataset.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import settings
from src.data.schema_extractor import SchemaExtractor


def main() -> None:
    extractor = SchemaExtractor(sample_values_per_column=3)

    for db_entry in settings.selected_databases:
        db_id = db_entry["name"]
        sqlite_path = settings.bird_root / "dev_databases" / db_id / f"{db_id}.sqlite"

        if not sqlite_path.exists():
            print(f"[skip] {db_id}: sqlite file not found at {sqlite_path}")
            continue

        tables = extractor.extract(sqlite_path, database_name=db_id)
        out_path = settings.processed_schema_dir / f"{db_id}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump([asdict(t) for t in tables], f, indent=2)

        print(f"[ok] {db_id}: extracted {len(tables)} tables -> {out_path}")


if __name__ == "__main__":
    main()
