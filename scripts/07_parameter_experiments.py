"""
Step 9: Offline parameter experiments supporting the design choices in Chapter 4.

E1  Embedding model x table representation x retrieval-query input
    (BGE-M3 vs E5-large-v2; full / no-sample-values / names-only blocks;
    question vs question + evidence) -> Recall@K and full coverage, K = 1..4.
E2  Schema Linker alpha x tau grid on the first-iteration retrieved tables of
    the final run -> elements kept, tables removed, gold tables removed,
    gold-column coverage.
E3  Iteration budget (1, 2, 3) for each run, from the logged SQL -> EX.
E4  Sampling temperature (0.0, 0.3, 0.7) for single-pass runs -> EX, executable
    rate, per-database EX, identical-SQL share, McNemar vs T = 0.0.

No LLM calls are made for E1–E3. E4 requires prior single-pass runs produced by
    python scripts/05_run_pipeline.py --max-iterations 1 --temperature T --out temp_T{T}_single.jsonl

Models must already be in the local Hugging Face cache.

Usage:
    python scripts/07_parameter_experiments.py
Outputs: results/experiments/{parameter_experiments.json, fig_exp_*.png, temperature_experiment.json}
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sqlglot
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer
from sqlglot import exp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import settings
from src.data.bird_loader import BirdLoader
from src.data.schema_extractor import TableSchema
from src.evaluation.retrieval_metrics import gold_tables_from_sql, recall_at_k
from src.evaluation.sql_metrics import _results_match, timed_execute
from src.execution.execution_engine import ExecutionEngine
from src.retrieval.faiss_index import FaissSchemaIndex

OUT_DIR = settings.results_dir / "experiments"
MODELS = {
    "BGE-M3": {"name": "BAAI/bge-m3", "query_prefix": "", "passage_prefix": ""},
    "E5-large-v2": {"name": "intfloat/e5-large-v2", "query_prefix": "query: ", "passage_prefix": "passage: "},
}
K_VALUES = [1, 2, 3, 4]
ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TAUS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
RUN_FILES = {"A (proposed)": "pipeline_runs.jsonl", "B (generation-only)": "pipeline_runs_genonly.jsonl",
             "C (zero-shot)": "pipeline_runs_zeroshot.jsonl"}


def render(table: TableSchema, variant: str) -> str:
    if variant == "full":
        return table.to_text()
    if variant == "no_samples":
        stripped = replace(table, columns=[replace(c, sample_values=[]) for c in table.columns])
        return stripped.to_text()
    if variant == "names_only":
        return f"{table.table_name}: " + ", ".join(c.name for c in table.columns)
    raise ValueError(variant)


def encode(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    return model.encode(texts, batch_size=8, convert_to_numpy=True, normalize_embeddings=True).astype("float32")


def experiment_embedding(questions, tables_by_db, gold) -> dict:
    results: dict = {}
    for label, spec in MODELS.items():
        model = SentenceTransformer(spec["name"])
        tok = model.tokenizer
        max_len = model.max_seq_length
        results[label] = {"max_seq_length": max_len, "variants": {}}
        for variant in ["full", "no_samples", "names_only"]:
            table_texts = {db: [render(t, variant) for t in ts] for db, ts in tables_by_db.items()}
            truncated = sum(len(tok(spec["passage_prefix"] + x)["input_ids"]) > max_len
                            for xs in table_texts.values() for x in xs)
            table_vecs = {db: encode(model, [spec["passage_prefix"] + x for x in xs]) for db, xs in table_texts.items()}
            for query_mode in ["question", "question+evidence"]:
                per_db = {}
                for db, ts in tables_by_db.items():
                    qs = [q for q in questions if q.db_id == db]
                    texts = [q.question if query_mode == "question" else f"{q.question} {q.evidence}".strip()
                             for q in qs]
                    qv = encode(model, [spec["query_prefix"] + x for x in texts])
                    order = np.argsort(-(qv @ table_vecs[db].T), axis=1)
                    names = [t.table_name for t in ts]
                    per_db[db] = {}
                    for k in K_VALUES:
                        rec, full = [], []
                        for row, q in zip(order, qs):
                            retrieved = {names[i] for i in row[:k]}
                            rec.append(recall_at_k(gold[q.question_id], retrieved))
                            full.append(gold[q.question_id] <= retrieved)
                        per_db[db][k] = {"recall": statistics.mean(rec), "full_coverage": statistics.mean(full)}
                overall = {
                    k: {
                        m: sum(per_db[db][k][m] * sum(q.db_id == db for q in questions) for db in per_db) / len(questions)
                        for m in ("recall", "full_coverage")
                    }
                    for k in K_VALUES
                }
                results[label]["variants"][f"{variant}|{query_mode}"] = {
                    "truncated_tables": truncated, "per_db": per_db, "overall": overall,
                }
                print(f"[E1] {label:12s} {variant:11s} {query_mode:18s} "
                      f"Recall@2={overall[2]['recall']:.3f} full@2={overall[2]['full_coverage']:.3f} "
                      f"truncated={truncated}")
        del model
    return results


def experiment_linker(questions_by_id, tables_by_db, runs_dir: Path) -> dict:
    model = SentenceTransformer(MODELS["BGE-M3"]["name"])
    records = [json.loads(line) for line in open(runs_dir / RUN_FILES["A (proposed)"], encoding="utf-8")]
    cases = []
    for r in records:
        by_name = {t.table_name: t for t in tables_by_db[r["db_id"]]}
        tabs = [by_name[n] for n in r["iterations"][0]["retrieved_tables"]]
        question = questions_by_id[r["question_id"]].question
        labels, owners, cols = [], [], []
        for t in tabs:
            labels.append(t.table_name); owners.append(t.table_name); cols.append(None)
            for c in t.columns:
                labels.append(f"{t.table_name}.{c.name}"); owners.append(t.table_name); cols.append(c.name.lower())
        qv = encode(model, [question])[0]
        sem = ((encode(model, labels) @ qv) + 1.0) / 2.0
        lex = np.array([fuzz.token_set_ratio(question, x) / 100.0 for x in labels])
        tree = sqlglot.parse_one(r["gold_sql"], read="sqlite")
        gold_cols = {c.name.lower() for c in tree.find_all(exp.Column)}
        gold_tabs = gold_tables_from_sql(r["gold_sql"], list(by_name))
        cases.append({"sem": sem, "lex": lex, "owners": owners, "cols": cols,
                      "tables": [t.table_name for t in tabs], "gold_cols": gold_cols, "gold_tabs": gold_tabs})

    grid = {}
    for a in ALPHAS:
        for tau in TAUS:
            kept_el = tot_el = removed = gold_removed = gc_tot = gc_hit = linked_cols = 0
            n_tab = 0
            for c in cases:
                score = a * c["sem"] + (1 - a) * c["lex"]
                keep = score >= tau
                kept_el += int(keep.sum()); tot_el += len(keep)
                kept_tables = {o for o, k in zip(c["owners"], keep) if k}
                for t in c["tables"]:
                    n_tab += 1
                    if t not in kept_tables:
                        removed += 1
                        gold_removed += t in c["gold_tabs"]
                lcols = {col for col, k in zip(c["cols"], keep) if k and col}
                linked_cols += len(lcols)
                all_cols = {col for col in c["cols"] if col}
                g = c["gold_cols"] & all_cols
                gc_tot += len(g); gc_hit += len(g & lcols)
            grid[f"{a}|{tau}"] = {
                "alpha": a, "tau": tau,
                "elements_kept_pct": kept_el / tot_el,
                "tables_removed": removed, "gold_tables_removed": gold_removed, "tables_total": n_tab,
                "gold_column_coverage": gc_hit / gc_tot if gc_tot else 0.0,
                "mean_linked_columns_per_question": linked_cols / len(cases),
            }
    chosen = grid[f"{settings.alpha}|{settings.tau}"]
    print(f"[E2] alpha={settings.alpha} tau={settings.tau}: kept={chosen['elements_kept_pct']:.3f} "
          f"removed={chosen['tables_removed']} gold_removed={chosen['gold_tables_removed']} "
          f"gold_col_cov={chosen['gold_column_coverage']:.3f}")
    return grid


def _execute_with_timeout(db_path: Path, sql: str, timeout: float) -> list | None:
    """In-process execution with the same timeout as the Execution Engine; None on error or timeout."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    deadline = time.monotonic() + timeout
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        return conn.execute(sql).fetchall()
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def experiment_iteration_budget(loader: BirdLoader, questions_by_id, runs_dir: Path) -> dict:
    cache: dict = {}

    def rows(db_path, sql):
        key = (str(db_path), sql)
        if key not in cache:
            cache[key] = _execute_with_timeout(db_path, sql, settings.execution_timeout_seconds) if sql else None
        return cache[key]

    out = {}
    for label, fname in RUN_FILES.items():
        records = [json.loads(line) for line in open(runs_dir / fname, encoding="utf-8")]
        out[label] = {}
        for budget in (1, 2, 3):
            correct = 0
            for r in records:
                db_path = loader.database_path(r["db_id"])
                g = rows(db_path, questions_by_id[r["question_id"]].gold_sql)
                its = r["iterations"]
                p = rows(db_path, its[min(budget, len(its)) - 1]["generated_sql"])
                correct += g is not None and p is not None and sorted(map(str, g)) == sorted(map(str, p))
            out[label][budget] = {"EX": correct / len(records), "llm_calls": sum(min(budget, len(r["iterations"])) for r in records)}
            print(f"[E3] {label:20s} budget={budget} EX={out[label][budget]['EX']:.4f} "
                  f"calls={out[label][budget]['llm_calls']}")
    return out


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    n = only_a + only_b
    if n == 0:
        return {"only_first_correct": 0, "only_second_correct": 0, "p_value": 1.0}
    tail = sum(math.comb(n, i) for i in range(0, min(only_a, only_b) + 1)) / 2 ** n
    return {"only_first_correct": only_a, "only_second_correct": only_b, "p_value": min(1.0, 2 * tail)}


def experiment_temperature(loader: BirdLoader, engine: ExecutionEngine) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--temperatures", nargs="+", default=["0.0", "0.3", "0.7"])
    args, _ = parser.parse_known_args()

    gold_cache: dict[int, list[tuple] | None] = {}
    runs: dict[str, list[dict]] = {}
    for t in args.temperatures:
        path = settings.results_dir / f"temp_T{t}_single.jsonl"
        if not path.exists():
            print(f"[E4] Skipping T={t}: {path} not found (run 05_run_pipeline.py --max-iterations 1 --temperature {t} first)")
            continue
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for r in records:
            db_path = loader.database_path(r["db_id"])
            if r["question_id"] not in gold_cache:
                gold_cache[r["question_id"]] = timed_execute(engine, db_path, r["gold_sql"])[0]
            pred = timed_execute(engine, db_path, r["final_sql"])[0] if r["final_sql"] else None
            r["correct"] = _results_match(gold_cache[r["question_id"]], pred)
        runs[t] = sorted(records, key=lambda r: r["question_id"])

    if not runs:
        print("[E4] No temperature runs found; skipping E4")
        return {}

    base_t = list(runs.keys())[0]
    base = runs[base_t]
    results: dict[str, dict] = {}
    for t, records in runs.items():
        n = len(records)
        correct = [r["correct"] for r in records]
        results[t] = {
            "n": n,
            "EX": sum(correct) / n,
            "executable_rate": sum(1 for r in records if r["iterations"][0]["execution_success"]) / n,
            "by_database": {
                db: sum(r["correct"] for r in records if r["db_id"] == db)
                / max(1, sum(1 for r in records if r["db_id"] == db))
                for db in [d["name"] for d in settings.selected_databases]
            },
            "identical_sql_to_base": sum(
                1 for r, b in zip(records, base) if (r["final_sql"] or "").strip() == (b["final_sql"] or "").strip()
            ) / n,
            "mcnemar_vs_base": mcnemar_exact(correct, [b["correct"] for b in base]) if t != base_t else None,
        }
        print(f"[E4] T={t}: EX={results[t]['EX']:.4f} executable={results[t]['executable_rate']:.4f} "
              f"identical_sql_to_T{base_t}={results[t]['identical_sql_to_base']:.3f} "
              f"by_db={ {k: round(v, 4) for k, v in results[t]['by_database'].items()} } "
              f"mcnemar={results[t]['mcnemar_vs_base']}")
    return results


def plot(e1: dict, e2: dict, e3: dict) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    variants = ["full|question", "no_samples|question", "names_only|question", "full|question+evidence"]
    vlabels = ["Full block", "No sample values", "Names only", "Full block +\nevidence in query"]
    width = 0.38
    x = np.arange(len(variants))
    for i, (m, color) in enumerate(zip(MODELS, ["#4A8CC7", "#C0504D"])):
        vals = [e1[m]["variants"][v]["overall"][2]["recall"] for v in variants]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=m, color=color)
        ax.bar_label(bars, fmt="%.3f", fontsize=8.5, padding=2)
    ax.set_xticks(x, vlabels)
    ax.set_ylabel("Mean Recall@2 (333 questions)")
    ax.set_ylim(0, 1)
    ax.set_title("Embedding model and table representation (K = 2)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT_DIR / "fig_exp_embedding.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, key, title, fmt in [(axes[0], "elements_kept_pct", "Share of schema elements kept", "{:.0%}"),
                                (axes[1], "gold_column_coverage", "Gold-SQL columns marked as linked", "{:.0%}")]:
        m = np.array([[e2[f"{a}|{t}"][key] for t in TAUS] for a in ALPHAS])
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(len(ALPHAS)):
            for j in range(len(TAUS)):
                ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(TAUS)), TAUS); ax.set_yticks(range(len(ALPHAS)), ALPHAS)
        ax.set_xlabel("τ"); ax.set_ylabel("α"); ax.set_title(title)
        ai, ti = ALPHAS.index(settings.alpha), TAUS.index(settings.tau)
        ax.add_patch(plt.Rectangle((ti - 0.5, ai - 0.5), 1, 1, fill=False, edgecolor="#B00020", linewidth=2))
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.suptitle("Schema Linker α × τ grid (first-iteration tables, final run)", fontweight="bold")
    fig.savefig(OUT_DIR / "fig_exp_linker_grid.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for label, marker in zip(e3, ["o", "s", "^"]):
        ys = [e3[label][b]["EX"] * 100 for b in (1, 2, 3)]
        ax.plot([1, 2, 3], ys, marker=marker, label=label)
        for b, y in zip((1, 2, 3), ys):
            ax.annotate(f"{y:.1f}", (b, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8.5)
    ax.set_xticks([1, 2, 3]); ax.set_xlabel("Maximum iterations allowed"); ax.set_ylabel("EX (%)")
    ax.set_title("Effect of the iteration budget"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT_DIR / "fig_exp_iteration_budget.png", dpi=200); plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    db_names = [d["name"] for d in settings.selected_databases]
    loader = BirdLoader(bird_root=settings.bird_root, selected_db_names=db_names)
    questions = loader.load_questions()
    questions_by_id = {q.question_id: q for q in questions}
    tables_by_db = {db: FaissSchemaIndex.load(settings.faiss_index_dir, db).metadata for db in db_names}
    gold = {q.question_id: gold_tables_from_sql(q.gold_sql, [t.table_name for t in tables_by_db[q.db_id]])
            for q in questions}

    e1 = experiment_embedding(questions, tables_by_db, gold)
    e2 = experiment_linker(questions_by_id, tables_by_db, settings.results_dir)
    e3 = experiment_iteration_budget(loader, questions_by_id, settings.results_dir)

    engine = ExecutionEngine()
    e4 = experiment_temperature(loader, engine)

    with open(OUT_DIR / "parameter_experiments.json", "w", encoding="utf-8") as f:
        json.dump({"embedding": e1, "linker_grid": e2, "iteration_budget": e3, "temperature": e4}, f, indent=2, default=str)
    if e4:
        (OUT_DIR / "temperature_experiment.json").write_text(json.dumps(e4, indent=2), encoding="utf-8")
    plot(e1, e2, e3)
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
