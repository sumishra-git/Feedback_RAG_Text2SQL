"""
Step 10: Supplementary analysis for Chapter 5 (no LLM calls).

Re-executes the logged SQL of all three runs and reports breakdowns that
summary.json does not contain:
  - Recall@K first vs final iteration, by database (runs A and C)
  - EX by number of gold tables (single-pass, proposed, generation-only)
  - silent errors split by first-iteration retrieval completeness
  - recovered questions by first-attempt category and iteration
  - run A vs run B first-iteration correctness flips

Usage:
    python scripts/10_chapter5_extras.py
Outputs: results/analysis/chapter5_extras.json,
         results/analysis/figures/fig_recall_first_final_by_db.png,
         results/analysis/figures/fig_ex_by_gold_tables.png
"""
from __future__ import annotations

import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_spec = importlib.util.spec_from_file_location(
    "analyze", Path(__file__).resolve().parent / "06_analyze_results.py"
)
analyze = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analyze)

settings = analyze.settings
DB_ORDER = ["financial", "debit_card_specializing", "thrombosis_prediction"]


def main() -> None:
    db_names = [d["name"] for d in settings.selected_databases]
    loader = analyze.BirdLoader(bird_root=settings.bird_root, selected_db_names=db_names)
    questions = {q.question_id: q for q in loader.load_questions()}
    schema_tables = {
        db: [t["table_name"] for t in json.load(open(settings.processed_schema_dir / f"{db}.json"))]
        for db in db_names
    }
    runs = analyze.load_runs()
    ex = analyze.Executor()

    gold = {}
    for qid, q in questions.items():
        res = ex.run(loader.database_path(q.db_id), q.gold_sql)
        gold[qid] = {
            "rows": res.rows if res.success else None,
            "relevant": analyze.gold_tables_from_sql(q.gold_sql, schema_tables[q.db_id]),
        }

    evaluated: dict[str, dict[int, list[dict]]] = {}
    for run_key, records in runs.items():
        evaluated[run_key] = {}
        for qid, rec in records.items():
            q = questions[qid]
            its = []
            for it in rec["iterations"]:
                res = ex.run(loader.database_path(q.db_id), it["generated_sql"])
                relevant = gold[qid]["relevant"]
                its.append({
                    "category": analyze.classify(res).value,
                    "correct": analyze.results_match(gold[qid]["rows"], res.rows if res.success else None),
                    "recall": analyze.recall_at_k(relevant, set(it["retrieved_tables"])) if relevant else None,
                })
            evaluated[run_key][qid] = its

    qids = sorted(set.intersection(*(set(v) for v in evaluated.values())))
    out: dict = {}

    # Recall first vs final by database
    recall_db = {}
    for run_key in ("proposed", "zeroshot"):
        recall_db[run_key] = {}
        for db in DB_ORDER:
            sel = [qid for qid in qids if questions[qid].db_id == db]
            first = [evaluated[run_key][q][0]["recall"] for q in sel]
            final = [evaluated[run_key][q][-1]["recall"] for q in sel]
            recall_db[run_key][db] = {
                "n": len(sel),
                "recall_first": sum(first) / len(first),
                "recall_final": sum(final) / len(final),
                "full_first": sum(r == 1.0 for r in first) / len(first),
                "full_final": sum(r == 1.0 for r in final) / len(final),
            }
    out["recall_by_database"] = recall_db

    # EX by number of gold tables
    def bucket(n: int) -> str:
        return "4+" if n >= 4 else str(n)

    configs = {
        "single_pass": ("proposed", 0),
        "proposed": ("proposed", -1),
        "genonly": ("genonly", -1),
    }
    ex_by_tables: dict = defaultdict(dict)
    for b in ["1", "2", "3", "4+"]:
        sel = [q for q in qids if bucket(len(gold[q]["relevant"])) == b]
        for cfg, (run_key, idx) in configs.items():
            correct = sum(evaluated[run_key][q][idx]["correct"] for q in sel)
            ex_by_tables[b][cfg] = {"n": len(sel), "correct": correct, "EX": correct / len(sel)}
    out["ex_by_gold_tables"] = ex_by_tables

    # Silent errors (proposed, final wrong but non-empty result)
    A = evaluated["proposed"]
    silent = [q for q in qids if not A[q][-1]["correct"] and A[q][-1]["category"] == "none"]
    silent_untriggered = [q for q in silent if len(A[q]) == 1]
    out["silent_errors"] = {
        "total": len(silent),
        "never_triggered": len(silent_untriggered),
        "never_triggered_incomplete_retrieval": sum(A[q][0]["recall"] < 1.0 for q in silent_untriggered),
        "all_silent_final_incomplete_retrieval": sum(A[q][-1]["recall"] < 1.0 for q in silent),
    }

    # Recovered questions
    recovered = [q for q in qids if not A[q][0]["correct"] and A[q][-1]["correct"]]
    regressed = [q for q in qids if A[q][0]["correct"] and not A[q][-1]["correct"]]
    out["recovered"] = {
        "count": len(recovered),
        "regressed": len(regressed),
        "by_first_category": dict(Counter(A[q][0]["category"] for q in recovered)),
        "by_iteration": dict(Counter(len(A[q]) for q in recovered)),
        "by_database": dict(Counter(questions[q].db_id for q in recovered)),
    }

    # Run A vs run B first-iteration flips
    B = evaluated["genonly"]
    out["first_iteration_flips_A_vs_B"] = {
        "only_A_correct": sum(A[q][0]["correct"] and not B[q][0]["correct"] for q in qids),
        "only_B_correct": sum(B[q][0]["correct"] and not A[q][0]["correct"] for q in qids),
    }

    out_path = settings.results_dir / "analysis" / "chapter5_extras.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    fig_dir = settings.results_dir / "analysis" / "figures"
    short = {"financial": "financial", "debit_card_specializing": "debit_card", "thrombosis_prediction": "thrombosis"}

    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.35
    xs = range(len(DB_ORDER))
    first = [recall_db["proposed"][db]["recall_first"] for db in DB_ORDER]
    final = [recall_db["proposed"][db]["recall_final"] for db in DB_ORDER]
    b1 = ax.bar([x - width / 2 for x in xs], first, width, label="First iteration (K = 2)", color="#9ecae1")
    b2 = ax.bar([x + width / 2 for x in xs], final, width, label="Final iteration", color="#3182bd")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{bar.get_height():.2f}", ha="center", fontsize=9)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{short[db]}\n(n = {recall_db['proposed'][db]['n']})" for db in DB_ORDER])
    ax.set_ylabel("Mean table Recall@K")
    ax.set_ylim(0, 1.1)
    ax.set_title("Recall@K before and after feedback-driven retrieval (proposed, few-shot)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_recall_first_final_by_db.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    labels = {"single_pass": "Single-pass RAG", "proposed": "Proposed framework", "genonly": "Generation-only"}
    colors = {"single_pass": "#bdbdbd", "proposed": "#3182bd", "genonly": "#fd8d3c"}
    buckets = ["1", "2", "3", "4+"]
    width = 0.27
    for i, cfg in enumerate(configs):
        vals = [ex_by_tables[b][cfg]["EX"] * 100 for b in buckets]
        bars = ax.bar([x + (i - 1) * width for x in range(len(buckets))], vals, width,
                      label=labels[cfg], color=colors[cfg])
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                    f"{bar.get_height():.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(buckets)))
    ax.set_xticklabels([f"{b} table{'s' if b != '1' else ''}\n(n = {ex_by_tables[b]['proposed']['n']})" for b in buckets])
    ax.set_ylabel("Execution Accuracy (%)")
    ax.set_title("Execution Accuracy by number of gold tables (few-shot)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_ex_by_gold_tables.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
