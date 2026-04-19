#!/usr/bin/env python3
"""JCQ nothink accuracy: 3 Qwen 3.6 quants + references."""
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['font.family'] = 'DejaVu Sans'
mpl.rcParams['axes.spines.top'] = False
mpl.rcParams['axes.spines.right'] = False

COLOR_Q35 = '#ff7043'
COLOR_Q36_BARTO = '#2e9649'
COLOR_Q36_UD = '#26c6da'
COLOR_Q36_MXFP4 = '#ab47bc'

labels = [
    'Qwen 3.5\nQ4_K_M\n(prev EVO-X2 article)',
    'Qwen 3.6\nbartowski\nQ4_K_M',
    'Qwen 3.6\nUnsloth\nUD-Q4_K_M',
    'Qwen 3.6\nUnsloth\nMXFP4_MOE',
]
colors = [COLOR_Q35, COLOR_Q36_BARTO, COLOR_Q36_UD, COLOR_Q36_MXFP4]

# nothink accuracy %
acc = [94.64, 95.98, 96.07, 95.53]

fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.bar(labels, acc, color=colors, edgecolor='white', linewidth=0.5)
ax.set_ylabel('Accuracy (%)')
ax.set_title('JCommonsenseQA v1.1 — nothink (3-shot, 1119 questions)\nEVO-X2 Vulkan b8838',
             fontsize=13, fontweight='bold')
ax.set_ylim(93.5, 97.0)
ax.grid(axis='y', alpha=0.3)

for bar, v in zip(bars, acc):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.05,
            f'{v:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)

# Add annotation line for Qwen 3.6 band
ax.axhline(y=95.98, xmin=0.28, xmax=0.97, color='gray', linestyle=':', alpha=0.5)

plt.tight_layout()
out = '/home/claude/qwen36-evo-x2/charts/jcq_nothink_q36_evox2.png'
plt.savefig(out, dpi=120, bbox_inches='tight', facecolor='white')
print(f'Saved: {out}')
