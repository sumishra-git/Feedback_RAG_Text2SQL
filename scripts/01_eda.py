"""
Section 3.3 EDA runner.

Runs all nine EDA steps (SQL validation, missing/duplicate analysis, text
quality, schema complexity, question-to-schema overlap, join complexity,
SQL operation analysis, relationship analysis, difficulty distribution) for
each selected BIRD-dev database and writes:

    results/eda/<db_id>_eda.json   -- full detailed results per database
    results/eda/eda_summary.csv    -- one-row-per-database comparison table
                                       (paste straight into a thesis table)

This script does not depend on scripts/01_prepare_dataset.py having run
first -- it loads questions and extracts schema directly, so it can be run
as soon as the BIRD-dev databases are in place.

Usage:
    python scripts/01b_eda.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import settings
from src.data.bird_loader import BirdLoader
from src.data.schema_extractor import SchemaExtractor
from src.eda.eda_analysis import run_eda_for_database
from src.execution.execution_engine import ExecutionEngine


def _print_summary(result: dict) -> None:
    db_id = result["db_id"]
    sv = result["sql_validation"]
    md = result["missing_and_duplicates"]
    tq = result["text_quality"]
    sc = result["schema_complexity"]
    qs = result["question_to_schema_overlap"]
    jc = result["join_complexity"]
    so = result["sql_operations"]
    rel = result["relationships"]
    dd = result["difficulty_distribution"]

    print(f"\n{'=' * 70}\n{db_id}\n{'=' * 70}")
    print(f"Questions evaluated          : {sv['total_questions']}")
    print(f"SQL validation pass rate     : {sv['pass_rate']:.1%}  ({sv['num_failed']} failed)")
    print(f"Missing question text        : {md['num_missing_question_text']}")
    print(f"Missing gold SQL             : {md['num_missing_gold_sql']}")
    print(f"Duplicate question texts     : {md['num_duplicate_question_texts']}")
    print(f"Text issues (double-space)   : {tq['num_double_space_issues']}")
    print(f"Text issues (lead/trail ws)  : {tq['num_leading_trailing_whitespace_issues']}")
    print(f"Tables / Columns / FKs       : {sc['num_tables']} / {sc['num_columns']} / {sc['num_foreign_keys']}")
    print(f"Avg columns per table        : {sc['avg_columns_per_table']:.1f}")
    print(f"Avg question-schema overlap  : {qs['avg_overlap_ratio']:.2f}")
    print(f"Low-overlap questions (<{qs['low_overlap_threshold']})  : "
          f"{qs['num_low_overlap_questions']} ({qs['pct_low_overlap_questions']:.1%})")
    print(f"Join complexity (low/med/high): "
          f"{jc['bucket_counts']['low']} / {jc['bucket_counts']['medium']} / {jc['bucket_counts']['high']}")
    print(f"Aggregation / GroupBy / OrderBy: "
          f"{so['counts']['aggregation']} / {so['counts']['group_by']} / {so['counts']['order_by']}")
    print(f"Nested queries                : {so['counts']['nested_query']}")
    print(f"Declared relationships        : {rel['num_relationships']}")
    if rel["isolated_tables"]:
        print(f"Isolated tables (no FK either way): {rel['isolated_tables']}")
    print(f"Difficulty distribution       : {dd['counts']}")


def _summary_row(result: dict) -> dict:
    sv, sc, qs, jc, dd = (
        result["sql_validation"], result["schema_complexity"],
        result["question_to_schema_overlap"], result["join_complexity"],
        result["difficulty_distribution"],
    )
    return {
        "db_id": result["db_id"],
        "num_questions": sv["total_questions"],
        "sql_validation_pass_rate": round(sv["pass_rate"], 3),
        "num_tables": sc["num_tables"],
        "num_columns": sc["num_columns"],
        "num_foreign_keys": sc["num_foreign_keys"],
        "avg_question_schema_overlap": round(qs["avg_overlap_ratio"], 3),
        "pct_low_overlap_questions": round(qs["pct_low_overlap_questions"], 3),
        "join_low": jc["bucket_counts"]["low"],
        "join_medium": jc["bucket_counts"]["medium"],
        "join_high": jc["bucket_counts"]["high"],
        "simple": dd["counts"].get("simple", 0),
        "moderate": dd["counts"].get("moderate", 0),
        "challenging": dd["counts"].get("challenging", 0),
    }


def main() -> None:
    db_names = [d["name"] for d in settings.selected_databases]
    loader = BirdLoader(bird_root=settings.bird_root, selected_db_names=db_names)
    extractor = SchemaExtractor(sample_values_per_column=3)
    engine = ExecutionEngine()

    all_questions = loader.load_questions()

    eda_dir = settings.results_dir / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for db_id in db_names:
        db_path = loader.database_path(db_id)
        if not db_path.exists():
            print(f"[skip] {db_id}: sqlite file not found at {db_path}")
            continue

        db_questions = [q for q in all_questions if q.db_id == db_id]
        tables = extractor.extract(db_path, database_name=db_id)

        result = run_eda_for_database(db_id, db_questions, tables, db_path, engine)

        out_path = eda_dir / f"{db_id}_eda.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=str)

        _print_summary(result)
        summary_rows.append(_summary_row(result))
        print(f"\n[saved] {out_path}")

    if summary_rows:
        csv_path = eda_dir / "eda_summary.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\n[saved] comparison table -> {csv_path}")


if __name__ == "__main__":
    main()
