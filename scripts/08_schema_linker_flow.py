"""
Schema Linker Filtering Flow Diagram

Shows the filtering pipeline from retrieved tables to linked columns.
Based on offline evaluation statistics from the final run.
Simple vertical flow with arrows and text, no boxes.
"""
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(5, 8))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# Colors
arrow_color = '#2c5f7c'
text_color = '#333333'

# Function to draw an arrow
def draw_arrow(x1, y1, x2, y2, label=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
               arrowprops=dict(arrowstyle='->', lw=2, color=arrow_color, shrinkA=0, shrinkB=0),
               zorder=1)
    if label:
        ax.text((x1 + x2)/2, (y1 + y2)/2 + 2, label, ha='center', va='bottom',
               fontsize=9, color=arrow_color, fontweight='bold')

# Draw text nodes with arrows
y_positions = [85, 68, 51, 34, 17]
texts = [
    '666 tables retrieved\n(333 questions × K = 2)',
    '10,332 elements scored\n(tables + columns)',
    'τ = 0.5 threshold applied\n→ 2 tables removed (neither in gold SQL)',
    '664 tables retained\n(~75% of elements pass)',
    '95% of gold SQL columns marked\n(some false positives included)'
]

for i, (y, text) in enumerate(zip(y_positions, texts)):
    ax.text(50, y, text, ha='center', va='center',
           fontsize=11, color=text_color, fontweight='bold')
    if i < len(y_positions) - 1:
        draw_arrow(50, y - 4, 50, y_positions[i+1] + 4)

# Title
ax.text(50, 98, 'Schema Linker Filtering Pipeline', ha='center', va='top',
       fontsize=13, fontweight='bold', color=arrow_color)

plt.tight_layout()
plt.savefig('results/analysis/figures/fig_schema_linker_flow.png', dpi=300, bbox_inches='tight')
plt.savefig('results/analysis/figures/fig_schema_linker_flow.pdf', bbox_inches='tight')
plt.savefig('results/analysis/figures/fig_schema_linker_flow.svg', bbox_inches='tight')
print('saved results/analysis/figures/fig_schema_linker_flow.png')
print('saved results/analysis/figures/fig_schema_linker_flow.pdf')
print('saved results/analysis/figures/fig_schema_linker_flow.svg')
