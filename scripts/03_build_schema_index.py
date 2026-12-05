"""
Step 2: Embed each database's table representations with BAAI BGE-M3 and
build/save a FAISS IndexFlatIP per database.

Requires scripts/01_prepare_dataset.py to have run first.

Usage:
    python scripts/02_build_schema_index.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import settings
from src.data.schema_extractor import ColumnInfo, ForeignKeyInfo, TableSchema
from src.embedding.schema_embedder import SchemaEmbedder
from src.retrieval.faiss_index import FaissSchemaIndex


def _load_tables(db_id: str) -> list[TableSchema]:
    path = settings.processed_schema_dir / f"{db_id}.json"
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    tables = []
    for t in raw:
        columns = [ColumnInfo(**c) for c in t["columns"]]
        foreign_keys = [ForeignKeyInfo(**fk) for fk in t["foreign_keys"]]
        tables.append(
            TableSchema(
                table_name=t["table_name"],
                database_name=t["database_name"],
                columns=columns,
                foreign_keys=foreign_keys,
            )
        )
    return tables


def main() -> None:
    embedder = SchemaEmbedder()

    for db_entry in settings.selected_databases:
        db_id = db_entry["name"]
        schema_json_path = settings.processed_schema_dir / f"{db_id}.json"
        if not schema_json_path.exists():
            print(f"[skip] {db_id}: run 01_prepare_dataset.py first")
            continue

        tables = _load_tables(db_id)
        embeddings, tables = embedder.embed_tables(tables)

        index = FaissSchemaIndex(dimension=embeddings.shape[1])
        index.add(embeddings, tables)
        index.save(settings.faiss_index_dir, db_id)

        print(f"[ok] {db_id}: indexed {len(tables)} tables (dim={embeddings.shape[1]})")


if __name__ == "__main__":
    main()
