"""
Draws Figure 2.1 (literature-review themes) in the style of a simple
left-to-right framework diagram.

Usage:
    python scripts/08_lit_themes_figure.py
Output:
    results/analysis/figures/fig_lit_themes.png / .pdf
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "analysis" / "figures"

BOX_FACE = "#4472C4"
BOX_EDGE = "#2F528F"
GAP_FACE = "#1F3864"
ARROW_FACE = "#DAE3F3"

STAGES = [
    ("Theme 1", "Enterprise Text-to-SQL\nusing LLMs", BOX_FACE),
    ("Theme 2", "Traditional\nsingle-pass RAG", BOX_FACE),
    ("Theme 3", "Advanced / iterative\nRAG techniques", BOX_FACE),
    ("Outcome", "Research gap:\nfeedback-driven RAG", GAP_FACE),
]


def main() -> None:
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]

    box_w, box_h, gap = 3.6, 1.35, 0.85
    total_w = len(STAGES) * box_w + (len(STAGES) - 1) * gap
    fig, ax = plt.subplots(figsize=(12, 2.0))
    ax.set_xlim(-0.2, total_w + 0.2)
    ax.set_ylim(-0.15, box_h + 0.15)
    ax.axis("off")

    for i, (tag, label, face) in enumerate(STAGES):
        x = i * (box_w + gap)
        ax.add_patch(FancyBboxPatch(
            (x, 0), box_w, box_h, boxstyle="round,pad=0.02,rounding_size=0.22",
            facecolor=face, edgecolor=BOX_EDGE, linewidth=1.2,
        ))
        ax.text(x + box_w / 2, box_h - 0.25, tag, ha="center", va="center",
                fontsize=10, color="#DCE6F5", style="italic")
        ax.text(x + box_w / 2, box_h / 2 - 0.12, label, ha="center", va="center",
                fontsize=12, color="white", fontweight="bold", linespacing=1.25)

        if i < len(STAGES) - 1:
            ax0 = x + box_w + 0.18
            ax.add_patch(FancyArrow(
                ax0, box_h / 2, gap - 0.36, 0, width=0.16, head_width=0.36,
                head_length=0.22, length_includes_head=True,
                facecolor=ARROW_FACE, edgecolor=BOX_FACE, linewidth=1.2,
            ))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = OUT_DIR / f"fig_lit_themes.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"[ok] {out}")


if __name__ == "__main__":
    main()
