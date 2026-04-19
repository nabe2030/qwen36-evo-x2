#!/usr/bin/env python3
"""Thinking ON/OFF effect comparison across environments."""
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

mpl.rcParams['font.family'] = 'DejaVu Sans'
mpl.rcParams['axes.spines.top'] = False
mpl.rcParams['axes.spines.right'] = False

# Colors
COLOR_Q35_EVOX2  = '#ff7043'  # Qwen 3.5 EVO-X2 (prev article) - orange
COLOR_Q35_DGX    = '#c0392b'  # Qwen 3.5 DGX Spark (darker orange/red)
COLOR_Q36_DGX    = '#7f8c8d'  # Qwen 3.6 DGX Spark (gray, reference)
COLOR_Q36_EVOX2  = '#2e9649'  # Qwen 3.6 EVO-X2 (this article) - green (bartowski Q4_K_M)

# Data: 4 rows -> (nothink, think)
groups = [
    ('Qwen 3.5 Q4_K_M\nEVO-X2 (prev article)',         94.64, 83.91, COLOR_Q35_EVOX2),
    ('Qwen 3.5 MXFP4_MOE\nDGX Spark',                   96.16, 89.28, COLOR_Q35_DGX),
    ('Qwen 3.6 MXFP4_MOE\nDGX Spark (yesterday)',       95.98, 96.43, COLOR_Q36_DGX),
    ('Qwen 3.6 bartowski Q4_K_M\nEVO-X2 (this article)', 95.98, 96.87, COLOR_Q36_EVOX2),
]

fig, ax = plt.subplots(figsize=(13, 6.5))

x = np.arange(len(groups))
w = 0.36

nothink_vals = [g[1] for g in groups]
think_vals = [g[2] for g in groups]
colors = [g[3] for g in groups]

b1 = ax.bar(x - w/2, nothink_vals, w, color=[c + '99' for c in colors],  # lighter
            edgecolor='white', linewidth=0.5, label='Thinking OFF (nothink)')
b2 = ax.bar(x + w/2, think_vals, w, color=colors,
            edgecolor='white', linewidth=0.5, label='Thinking ON')

# Value labels
for i, (bar, v) in enumerate(zip(b1, nothink_vals)):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.2,
            f'{v:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
for i, (bar, v) in enumerate(zip(b2, think_vals)):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.2,
            f'{v:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

# Delta annotations
for i, g in enumerate(groups):
    delta = g[2] - g[1]
    delta_str = f'{delta:+.2f}pt'
    color = '#d32f2f' if delta < 0 else '#2e7d32'
    # Place delta label above both bars
    ymax = max(g[1], g[2])
    ax.annotate(delta_str, xy=(i, ymax + 2.5), ha='center',
                fontsize=11, fontweight='bold', color=color)

ax.set_xticks(x)
ax.set_xticklabels([g[0] for g in groups], fontsize=9.5)
ax.set_ylabel('Accuracy (%)', fontsize=11)
ax.set_title('Thinking Mode Effect on JCQ Accuracy\nQwen 3.5 regression → Qwen 3.6 recovery',
             fontsize=13, fontweight='bold')
ax.set_ylim(80, 102)
ax.grid(axis='y', alpha=0.3)
ax.legend(loc='lower right', fontsize=10, framealpha=0.95)

plt.tight_layout()
out = '/home/claude/qwen36-evo-x2/charts/thinking_effect_q36_evox2.png'
plt.savefig(out, dpi=120, bbox_inches='tight', facecolor='white')
print(f'Saved: {out}')
