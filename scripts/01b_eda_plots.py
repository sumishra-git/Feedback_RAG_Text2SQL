"""
EDA figures for the dataset-analysis section.

Reads results/eda/<db_id>_eda.json (written by scripts/01_eda.py) and, for the
overlap distribution, recomputes the per-question overlap ratio with the same
tokenisation used in src/eda/eda_analysis.py.

Usage:
    python scripts/01b_eda_plots.py
Output:
    results/eda/figures/fig_eda_*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import settings
from src.data.bird_loader import BirdLoader
from src.data.schema_extractor import SchemaExtractor
from src.eda.eda_analysis import _informative_tokens, _schema_vocabulary

DB_LABELS = {
    "financial": "financial",
    "debit_card_specializing": "debit_card_specializing",
    "thrombosis_prediction": "thrombosis_prediction",
}
DB_COLORS = {
    "financial": "#2F6EA5",
    "debit_card_specializing": "#2E7D4F",
    "thrombosis_prediction": "#C0661A",
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _save(fig, out_dir: Path, name: str) -> None:
    out = out_dir / f"{name}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[ok] {out}")


def plot_schema_complexity(eda: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, len(eda), figsize=(14, 4.2), sharey=True,
                             gridspec_kw={"width_ratios": [len(r["schema_complexity"]["columns_per_table"]) + 1
                                                           for r in eda.values()]})
    for ax, (db, r) in zip(axes, eda.items()):
        sc = r["schema_complexity"]
        cols = sc["columns_per_table"]
        names = list(cols.keys())
        vals = list(cols.values())
        bars = ax.bar(names, vals, color=DB_COLORS[db], alpha=0.85)
        ax.bar_label(bars, fontsize=9, padding=2)
        ax.set_title(f"{DB_LABELS[db]}\n{sc['num_tables']} tables, {sc['num_columns']} columns, "
                     f"{sc['num_foreign_keys']} FKs", fontsize=10.5)
        ax.tick_params(axis="x", rotation=45, labelsize=9)
    axes[0].set_ylabel("Columns per table")
    fig.suptitle("Schema complexity by database", fontweight="bold", y=1.04)
    _save(fig, out_dir, "fig_eda_schema_complexity")


def plot_overlap(ratios: dict[str, list[float]], eda: dict, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    dbs = list(ratios.keys())
    data = [ratios[d] for d in dbs]
    bp = ax.boxplot(data, orientation="horizontal", patch_artist=True, widths=0.55, showfliers=False,
                    medianprops=dict(color="black", linewidth=1.5))
    for patch, d in zip(bp["boxes"], dbs):
        patch.set_facecolor(DB_COLORS[d])
        patch.set_alpha(0.55)
    rng = np.random.default_rng(0)
    for i, d in enumerate(dbs, start=1):
        y = i + rng.uniform(-0.18, 0.18, len(ratios[d]))
        ax.scatter(ratios[d], y, s=9, color=DB_COLORS[d], alpha=0.6, zorder=3)
    threshold = next(iter(eda.values()))["question_to_schema_overlap"]["low_overlap_threshold"]
    ax.axvline(threshold, color="#B00020", linestyle="--", linewidth=1.3)
    ax.text(threshold + 0.01, len(dbs) + 0.45, f"low-overlap threshold ({threshold})",
            color="#B00020", fontsize=9.5, va="center")
    labels = []
    for d in dbs:
        qs = eda[d]["question_to_schema_overlap"]
        labels.append(f"{DB_LABELS[d]}\nmean {qs['avg_overlap_ratio']:.2f}, "
                      f"{qs['pct_low_overlap_questions']:.0%} low")
    ax.set_yticks(range(1, len(dbs) + 1), labels, fontsize=9.5)
    ax.set_ylim(0.4, len(dbs) + 0.7)
    ax.set_xlim(-0.02, 1.0)
    ax.set_xlabel("Share of question words found in schema table/column names")
    ax.set_title("Question-to-schema lexical overlap")
    _save(fig, out_dir, "fig_eda_question_schema_overlap")


def _stacked_percent(ax, eda: dict, key: str, sub: str, order: list[str], colors: list[str],
                     labels: list[str]) -> None:
    dbs = list(eda.keys())
    left = np.zeros(len(dbs))
    for cat, color, label in zip(order, colors, labels):
        counts = np.array([eda[d][key][sub][cat] for d in dbs], dtype=float)
        totals = np.array([sum(eda[d][key][sub].values()) for d in dbs], dtype=float)
        pct = counts / totals * 100
        bars = ax.barh([DB_LABELS[d] for d in dbs], pct, left=left, color=color, label=label,
                       edgecolor="white")
        for b, p, c in zip(bars, pct, counts):
            if p >= 6:
                ax.text(b.get_x() + b.get_width() / 2, b.get_y() + b.get_height() / 2,
                        f"{p:.0f}%\n({int(c)})", ha="center", va="center", fontsize=8.8,
                        color="white", fontweight="bold")
        left += pct
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of questions (%)")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=len(order), frameon=False)


def plot_join_complexity(eda: dict, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    _stacked_percent(ax, eda, "join_complexity", "bucket_counts",
                     ["low", "medium", "high"], ["#9CC3E6", "#4A8CC7", "#1F4E79"],
                     ["Low (0 joins)", "Medium (1 join)", "High (2+ joins)"])
    ax.set_title("Join complexity of gold SQL")
    _save(fig, out_dir, "fig_eda_join_complexity")


def plot_difficulty(eda: dict, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    _stacked_percent(ax, eda, "difficulty_distribution", "counts",
                     ["simple", "moderate", "challenging"], ["#8BC79A", "#E3A857", "#C0504D"],
                     ["Simple", "Moderate", "Challenging"])
    ax.set_title("BIRD difficulty distribution")
    _save(fig, out_dir, "fig_eda_difficulty")


def plot_relationships(eda: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, len(eda), figsize=(18, 6.5), gridspec_kw={"width_ratios": [1.6, 1.2, 0.8]})
    for ax, (db, r) in zip(axes, eda.items()):
        rels = r["relationships"]["relationships"]
        most = r["relationships"]["most_referenced_tables"]
        isolated = r["relationships"]["isolated_tables"]
        g = nx.DiGraph()
        g.add_nodes_from(isolated)
        for rel in rels:
            g.add_edge(rel["from_table"], rel["to_table"], label=rel["from_column"])
        levels: dict[int, list[str]] = {}
        for n in sorted(g.nodes):
            depth = max((len(p) - 1 for t in g.nodes for p in nx.all_simple_paths(g, n, t)), default=0)
            levels.setdefault(depth, []).append(n)
        pos = {n: (i - (len(ns) - 1) / 2, -depth) for depth, ns in levels.items() for i, n in enumerate(ns)}
        node_size = 1500
        nx.draw_networkx_nodes(g, pos, ax=ax, node_size=node_size, node_color=DB_COLORS[db], alpha=0.85)
        nx.draw_networkx_edges(g, pos, ax=ax, node_size=node_size, edge_color="#555555", width=1.3,
                               arrowsize=16, arrowstyle="-|>")
        nx.draw_networkx_labels(g, pos, ax=ax, font_size=8, font_weight="bold")
        nx.draw_networkx_edge_labels(g, pos, ax=ax, edge_labels=nx.get_edge_attributes(g, "label"),
                                     font_size=7, rotate=True, label_pos=0.35,
                                     bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none"))
        ax.margins(0.25)
        unique = g.number_of_edges()
        note = f"Declared FKs: {len(rels)}" + (f" ({unique} unique)" if unique != len(rels) else "")
        if most:
            note += f"\nMost referenced: {most[0][0]} ({most[0][1]} links)"
        if isolated:
            note += f"\nIsolated tables: {', '.join(isolated)}"
        ax.text(0.02, 0.02, note, transform=ax.transAxes, fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#F5F5F5", edgecolor="none"))
        ax.set_title(f"{DB_LABELS[db]}", fontsize=11, fontweight="bold")
        ax.axis("off")
    fig.suptitle("Declared foreign-key relationships (arrow: referencing table → referenced table, "
                 "label: foreign-key column)", fontweight="bold", y=1.02)
    _save(fig, out_dir, "fig_eda_relationships")


def plot_text_lengths(questions: list, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for ax, db in zip(axes, DB_LABELS.keys()):
        qs = [q for q in questions if q.db_id == db]
        q_len = [len(q.question.split()) for q in qs]
        e_len = [len(q.evidence.split()) for q in qs if q.evidence]
        ax.hist(q_len, bins=18, color=DB_COLORS[db], alpha=0.7, label="Question", edgecolor="white")
        ax.hist(e_len, bins=18, color="#9E9E9E", alpha=0.6, label="Evidence", edgecolor="white")
        ax.set_title(f"{DB_LABELS[db]} (n={len(qs)})", fontsize=10.5)
        ax.set_xlabel("Words")
        ax.legend(fontsize=8.5, frameon=False)
    axes[0].set_ylabel("Number of questions")
    fig.suptitle("Question and evidence text length (words)", fontweight="bold", y=1.02)
    _save(fig, out_dir, "fig_eda_text_lengths")


def plot_sql_operations(eda: dict, out_dir: Path) -> None:
    ops = ["multi_table_join", "aggregation", "order_by", "group_by", "nested_query"]
    op_labels = ["Multi-table join", "Aggregation", "ORDER BY", "GROUP BY", "Nested query"]
    dbs = list(eda.keys())
    x = np.arange(len(ops))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    for i, d in enumerate(dbs):
        vals = [eda[d]["sql_operations"]["percentages"][o] * 100 for o in ops]
        bars = ax.bar(x + (i - 1) * w, vals, w, color=DB_COLORS[d], label=DB_LABELS[d], alpha=0.9)
        ax.bar_label(bars, fmt="%.0f", fontsize=8.5, padding=2)
    ax.set_xticks(x, op_labels)
    ax.set_ylabel("Share of gold SQL queries (%)")
    ax.set_ylim(0, 105)
    ax.set_title("SQL operations in gold queries")
    ax.legend(frameon=False, fontsize=9.5)
    _save(fig, out_dir, "fig_eda_sql_operations")


def main() -> None:
    db_names = [d["name"] for d in settings.selected_databases]
    eda_dir = settings.results_dir / "eda"
    out_dir = eda_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    eda = {}
    for db in db_names:
        path = eda_dir / f"{db}_eda.json"
        if not path.exists():
            raise SystemExit(f"Missing {path}; run scripts/01_eda.py first.")
        eda[db] = json.loads(path.read_text(encoding="utf-8"))

    loader = BirdLoader(bird_root=settings.bird_root, selected_db_names=db_names)
    extractor = SchemaExtractor(sample_values_per_column=3)
    questions = loader.load_questions()
    ratios: dict[str, list[float]] = {}
    for db in db_names:
        vocab = _schema_vocabulary(extractor.extract(loader.database_path(db), database_name=db))
        vals = []
        for q in questions:
            if q.db_id != db:
                continue
            toks = _informative_tokens(q.question)
            if toks:
                vals.append(len(toks & vocab) / len(toks))
        ratios[db] = vals

    plot_schema_complexity(eda, out_dir)
    plot_overlap(ratios, eda, out_dir)
    plot_join_complexity(eda, out_dir)
    plot_sql_operations(eda, out_dir)
    plot_difficulty(eda, out_dir)
    plot_relationships(eda, out_dir)
    plot_text_lengths(questions, out_dir)


if __name__ == "__main__":
    main()
