"""
Draws the BGE-M3 architecture figure for Section 4.5.1.
Values follow the public model configuration (BAAI/bge-m3 config.json,
1_Pooling/config.json) and Chen et al. (2024), Sections 3.2-3.3 and Appendix B.1.

Usage:
    python scripts/10_bge_m3_architecture.py
Output:
    results/analysis/figures/fig_bge_m3_architecture.png / .pdf / .svg
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "analysis" / "figures"

C_INPUT = ("#F2F2F2", "#555555")
C_EMBED = ("#E3F0FB", "#2F6EA5")
C_ENC = ("#E6F4EA", "#2E7D4F")
C_USED = ("#FDEBD9", "#C0661A")
C_UNUSED = ("#FAFAFA", "#9E9E9E")


def box(ax, x, y, w, h, title, lines, colors, dashed=False, title_size=10.5, body_size=9.2):
    face, edge = colors
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
        facecolor=face, edgecolor=edge, linewidth=1.6,
        linestyle="--" if dashed else "-",
    ))
    ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top",
            fontsize=title_size, fontweight="bold", color=edge)
    ax.text(x + w / 2, y + h - 3.6, "\n".join(lines), ha="center", va="top",
            fontsize=body_size, color="#222222", linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color="#444444", dashed=False):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
        color=color, linewidth=1.4, linestyle="--" if dashed else "-",
    ))


def main() -> None:
    fig, ax = plt.subplots(figsize=(11, 12.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 118)
    ax.axis("off")

    cx, w = 22, 56

    box(ax, cx, 106, w, 9, "Input text (≤ 8,192 tokens)",
        ["Table block (Section 4.4) or question"], C_INPUT)
    arrow(ax, 50, 106, 50, 103)

    box(ax, cx, 92, w, 10.5, "SentencePiece tokenizer (XLM-RoBERTa)",
        ["Vocabulary 250,002 sub-word tokens",
         "<s> ([CLS])  t₁  t₂  …  tₙ  </s>"], C_EMBED)
    arrow(ax, 50, 92, 50, 89)

    box(ax, cx, 77, w, 11.5, "Embedding layer",
        ["Token embedding (250,002 × 1,024)",
         "+ absolute position embedding (8,194 × 1,024)",
         "→ LayerNorm, dropout 0.1"], C_EMBED)
    arrow(ax, 50, 77, 50, 74)

    ax.add_patch(FancyBboxPatch(
        (cx - 2, 41), w + 4, 32.5, boxstyle="round,pad=0.25,rounding_size=1.0",
        facecolor="white", edgecolor=C_ENC[1], linewidth=2.0,
    ))
    ax.text(50, 72.4, "Transformer encoder layer  × 24", ha="center", va="top",
            fontsize=11, fontweight="bold", color=C_ENC[1])
    box(ax, cx + 3, 58, w - 6, 10.5, "Multi-head self-attention",
        ["16 heads × 64 dimensions (hidden size 1,024)",
         "→ Add & LayerNorm"], C_ENC, title_size=10, body_size=9)
    arrow(ax, 50, 58, 50, 55.5)
    box(ax, cx + 3, 43.5, w - 6, 11.5, "Feed-forward network",
        ["1,024 → 4,096 (GELU) → 1,024",
         "→ Add & LayerNorm"], C_ENC, title_size=10, body_size=9)
    arrow(ax, 50, 41, 50, 38)

    box(ax, cx, 28, w, 9.5, "Final hidden states  H",
        ["n × 1,024 (one vector per token)"], C_ENC)

    hy, hw, hh = 4, 29, 17
    xs = [2, 35.5, 69]
    arrow(ax, 50, 28, xs[0] + hw / 2, hy + hh, color=C_USED[1])
    arrow(ax, 50, 28, xs[1] + hw / 2, hy + hh, color=C_UNUSED[1], dashed=True)
    arrow(ax, 50, 28, xs[2] + hw / 2, hy + hh, color=C_UNUSED[1], dashed=True)

    box(ax, xs[0], hy, hw, hh, "Dense head (used)",
        ["CLS pooling: e = norm(H[0])",
         "1,024-dim, ‖e‖₂ = 1",
         "s_dense = ⟨e_q, e_p⟩",
         "→ FAISS (Section 4.6)"], C_USED, body_size=8.8)
    box(ax, xs[1], hy, hw, hh, "Sparse head (not used)",
        ["w_t = ReLU(W_lexᵀ H[i])",
         "W_lex: 1,024 × 1",
         "one weight per token",
         "s_lex = Σ w_qt · w_pt"], C_UNUSED, dashed=True, body_size=8.8)
    box(ax, xs[2], hy, hw, hh, "Multi-vector head (not used)",
        ["E = norm(W_mulᵀ H)",
         "W_mul: 1,024 × 1,024",
         "ColBERT late interaction",
         "s_mul = mean max E_q·E_pᵀ"], C_UNUSED, dashed=True, body_size=8.8)

    ax.text(50, 0.6,
            "Based on Chen et al. (2024) and the public BAAI/bge-m3 configuration. "
            "Approx. 567 M encoder parameters.",
            ha="center", va="bottom", fontsize=8.5, style="italic", color="#555555")

    ax.text(50, 1.9,
            "The dense head (CLS pooling) is used in this work. "
            "Sparse and multi-vector heads are available in the model but not invoked.",
            ha="center", va="bottom", fontsize=8.5, color="#444444")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        out = OUT_DIR / f"fig_bge_m3_architecture.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
