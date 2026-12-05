"""
Step 4: Compute Execution Accuracy and Valid Efficiency Score over
results/pipeline_runs.jsonl by re-running gold SQL for comparison.

(Retrieval metrics -- Recall@K / Precision@K -- require a gold schema-element
label per question, which is a separate annotation step; see
src/evaluation/retrieval_metrics.py and the README for how to supply it
once you've built that mapping for your selected BIRD subset.)

Usage:
    python scripts/04_evaluate.py
    python scripts/04_evaluate.py --runs pipeline_runs_zeroshot.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import settings
from src.data.bird_loader import BirdLoader
from src.evaluation.sql_metrics import (
    QuestionOutcome,
    execution_accuracy,
    timed_execute,
    valid_efficiency_score,
)
from src.execution.execution_engine import ExecutionEngine


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="pipeline_runs.jsonl", help="Run file under results/.")
    args = parser.parse_args()

    db_names = [d["name"] for d in settings.selected_databases]
    loader = BirdLoader(bird_root=settings.bird_root, selected_db_names=db_names)
    engine = ExecutionEngine()

    runs_path = settings.results_dir / args.runs
    outcomes: list[QuestionOutcome] = []

    with open(runs_path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            db_path = loader.database_path(record["db_id"])

            gold_rows, gold_time = timed_execute(engine, db_path, record["gold_sql"])
            if record["final_sql"]:
                pred_rows, pred_time = timed_execute(engine, db_path, record["final_sql"])
            else:
                pred_rows, pred_time = None, 0.0

            outcomes.append(
                QuestionOutcome(
                    gold_result=gold_rows,
                    predicted_result=pred_rows,
                    gold_exec_time_seconds=gold_time,
                    predicted_exec_time_seconds=pred_time,
                )
            )

    ex = execution_accuracy(outcomes)
    ves = valid_efficiency_score(outcomes)

    print(f"Questions evaluated : {len(outcomes)}")
    print(f"Execution Accuracy  : {ex:.4f}")
    print(f"Valid Efficiency Sc.: {ves:.4f}")

    summary_path = settings.results_dir / f"sql_metrics_summary_{Path(args.runs).stem}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {"num_questions": len(outcomes), "execution_accuracy": ex, "valid_efficiency_score": ves},
            f,
            indent=2,
        )
    print(f"\nSummary written to {summary_path}")


if __name__ == "__main__":
    main()
