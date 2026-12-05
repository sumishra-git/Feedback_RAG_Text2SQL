"""
Draws Figure 3.1 (end-to-end pipeline of the feedback-driven RAG framework).
Each box corresponds to one subsection of Chapter 3 (3.2 - 3.14).

Usage:
    python scripts/07_pipeline_diagram.py
Output:
    results/analysis/figures/fig_pipeline.png / .pdf / .svg
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "analysis" / "figures"

C_OFFLINE = ("#E3F0FB", "#2F6EA5")
C_ONLINE = ("#E6F4EA", "#2E7D4F")
C_FEEDBACK = ("#FDEBD9", "#C0661A")
C_DECISION = ("#FFF6CC", "#A08600")
C_EVAL = ("#EFE6F7", "#6A3FA0")
C_INPUT = ("#F2F2F2", "#555555")

BOX_W, BOX_H = 17.5, 9.0


def box(ax, x, y, w, h, title, lines, colors, title_size=10, body_size=9.6):
    face, edge = colors
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
        linewidth=1.4, edgecolor=edge, facecolor=face, zorder=2,
    ))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top",
            fontsize=title_size, fontweight="bold", color=edge, zorder=3)
    ax.text(x + w / 2, y + (h - 3.0) / 2, "\n".join(lines), ha="center", va="center",
            fontsize=body_size, color="#222222", linespacing=1.4, zorder=3)


def diamond(ax, cx, cy, w, h, text, colors=C_DECISION):
    face, edge = colors
    ax.add_patch(Polygon(
        [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
        closed=True, facecolor=face, edgecolor=edge, linewidth=1.4, zorder=2,
    ))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=9.5,
            fontweight="bold", color="#333333", zorder=3, linespacing=1.3)


def arrow(ax, points, label=None, label_pos=None, color="#333333", style="-|>",
          dashed=False, label_ha="center"):
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
        last = (x1, y1) == points[-1]
        ax.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle=style if last else "-",
            mutation_scale=13, linewidth=1.3, color=color,
            linestyle=(0, (4, 3)) if dashed else "solid",
            shrinkA=0, shrinkB=0, zorder=1,
        ))
    if label:
        lx, ly = label_pos
        ax.text(lx, ly, label, fontsize=9, ha=label_ha, va="center", color=color,
                style="italic", zorder=4,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none"))


def main() -> None:
    fig, ax = plt.subplots(figsize=(15, 9.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    xs = [1.5, 21.0, 40.5, 60.0, 79.5]
    cx = [x + BOX_W / 2 for x in xs]
    in_w = 16.0
    y_top = 45.0
    y_mid = 28.0

    # ---------------- Preparation (3.2 - 3.6) ----------------
    box(ax, xs[0], y_top, BOX_W, BOX_H, "3.2 Dataset", [
        "BIRD dev: 3 databases",
        "333 questions",
    ], C_OFFLINE)
    box(ax, xs[1], y_top, BOX_W, BOX_H, "3.3 EDA", [
        "Schema, joins, overlap",
        "and difficulty analysis",
    ], C_OFFLINE)
    box(ax, xs[2], y_top, BOX_W, BOX_H, "3.4 Data Preprocessing", [
        "Schema + sample values",
        "-> one text block per table",
    ], C_OFFLINE)
    box(ax, xs[3], y_top, BOX_W, BOX_H, "3.5 Schema Embedding", [
        "BGE-M3",
        "table-level embeddings",
    ], C_OFFLINE)
    box(ax, xs[4], y_top, BOX_W, BOX_H, "3.6 Store in FAISS Index", [
        "One index",
        "per database",
    ], C_OFFLINE)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, [(a + BOX_W + 0.3, y_top + BOX_H / 2), (b - 0.3, y_top + BOX_H / 2)])

    # ---------------- Query processing (3.7 - 3.11) ----------------
    box(ax, xs[0], y_mid + 1.0, in_w, BOX_H - 2.0, "User Input", [
        "NL question",
        "+ evidence",
    ], C_INPUT)
    box(ax, xs[1], y_mid, BOX_W, BOX_H, "3.7 Query Encoder", [
        "BGE-M3",
        "query embedding",
    ], C_ONLINE)
    box(ax, xs[2], y_mid, BOX_W, BOX_H, "3.8 Schema Retriever", [
        "Top-K tables",
        "K = 2 -> 3 -> 4",
    ], C_ONLINE)
    box(ax, xs[3], y_mid, BOX_W, BOX_H, "3.9 Schema Linker", [
        "Semantic + lexical",
        "matching",
    ], C_ONLINE)
    box(ax, xs[4], y_mid, BOX_W, BOX_H, "3.10 SQL Query Generator", [
        "GPT-4o-mini",
        "+ 3 few-shot examples",
    ], C_ONLINE)
    arrow(ax, [(xs[0] + in_w + 0.3, y_mid + BOX_H / 2), (xs[1] - 0.3, y_mid + BOX_H / 2)])
    # No direct link 3.7 -> 3.8
    arrow(ax, [(xs[2] + BOX_W + 0.3, y_mid + BOX_H / 2), (xs[3] - 0.3, y_mid + BOX_H / 2)])
    arrow(ax, [(xs[3] + BOX_W + 0.3, y_mid + BOX_H / 2), (xs[4] - 0.3, y_mid + BOX_H / 2)])

    # Query Encoder -> FAISS Index (3.7 -> 3.6)
    arrow(ax, [(cx[1], y_mid - 0.3), (cx[1], 5.0), (cx[4], 5.0), (cx[4], y_top + BOX_H + 0.3)],
          label="query", label_pos=(69.0, 5.5), color=C_ONLINE[1])

    # FAISS Index -> Schema Retriever (3.6 -> 3.8)
    arrow(ax, [(cx[4], y_top - 0.3), (cx[4], 40.0), (cx[2], 40.0), (cx[2], y_mid + BOX_H + 0.3)],
          label="schema index", label_pos=(69.0, 40.5), color=C_OFFLINE[1])

    # ---------------- Execution and feedback (3.11 - 3.13) ----------------
    y_bot = 11.0
    box(ax, xs[4], y_bot + 0.5, BOX_W, BOX_H - 1.0, "3.11 Execution Engine", [
        "Run SQL on SQLite",
    ], C_ONLINE)
    arrow(ax, [(cx[4], y_mid - 0.3), (cx[4], y_bot + BOX_H - 0.2)], label="SQL",
          label_pos=(cx[4], 23.0))

    d1x, d1y = 68.5, 15.5
    diamond(ax, d1x, d1y, 13.0, 9.0, "Success\nwith rows?")
    arrow(ax, [(xs[4] - 0.3, d1y), (d1x + 6.5, d1y)])

    box(ax, 37.5, y_bot, 20.0, BOX_H, "3.12 Feedback Controller", [
        "Classify error (rule-based)",
        "-> reformulate retrieval query",
    ], C_FEEDBACK)
    arrow(ax, [(d1x - 6.5, d1y), (57.8, d1y)], label="No",
          label_pos=(59.9, d1y + 1.6))

    d2x, d2y = 27.0, 15.5
    diamond(ax, d2x, d2y, 14.0, 9.5, "Iteration < 3\nand new tables?")
    arrow(ax, [(37.2, d2y), (d2x + 7.0, d2y)])
    arrow(ax, [(d2x, d2y + 4.75), (d2x, y_mid - 0.3)], label="Yes: retry, K + 1",
          label_pos=(d2x + 0.6, 23.0), color=C_FEEDBACK[1], label_ha="left")

    # ---------------- 3.13 loop boundary ----------------
    ax.add_patch(FancyBboxPatch(
        (19.3, 9.0), 80.0, 32.0, boxstyle="round,pad=0.2,rounding_size=1.2",
        linewidth=1.6, edgecolor=C_FEEDBACK[1], facecolor="none",
        linestyle=(0, (6, 4)), zorder=0,
    ))
    ax.text(99.0, 43.0, "3.13 Iterative Refinement Loop (max. 3 iterations)",
            fontsize=11, fontweight="bold", color=C_FEEDBACK[1], va="center", ha="right")

    # ---------------- 3.14 evaluation ----------------
    ax.add_patch(FancyBboxPatch(
        (19.3, 0.5), 80.0, 6.0, boxstyle="round,pad=0.25,rounding_size=0.8",
        linewidth=1.4, edgecolor=C_EVAL[1], facecolor=C_EVAL[0], zorder=2,
    ))
    ax.text(59.3, 4.5, "3.14 Metric Evaluation and Comparison",
            ha="center", va="center", fontsize=11, fontweight="bold", color=C_EVAL[1], zorder=3)
    ax.text(59.3, 2.0,
            "Retrieval: Recall@K, Precision@K   |   SQL: EX, VES   |   Loop: Convergence Rate, QRE",
            ha="center", va="center", fontsize=9.5, color="#222222", zorder=3, linespacing=1.4)

    arrow(ax, [(d1x, d1y - 4.5), (d1x, 6.5)], label="Yes",
          label_pos=(d1x + 0.6, 7.5), color=C_EVAL[1], label_ha="left")
    arrow(ax, [(d2x, d2y - 4.75), (d2x, 6.5)], label="No: keep last SQL",
          label_pos=(d2x + 0.6, 7.5), color=C_EVAL[1], label_ha="left")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        out = OUT_DIR / f"fig_pipeline.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"[ok] {out}")


if __name__ == "__main__":
    main()
