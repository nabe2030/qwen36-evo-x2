#!/usr/bin/env python3
"""VLM 3-task summary: Caption / JSON / PPE average latency for 3 Qwen 3.6 quants.
Also include Qwen 3.5 reference from prior article."""
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

mpl.rcParams['font.family'] = 'DejaVu Sans'
mpl.rcParams['axes.spines.top'] = False
mpl.rcParams['axes.spines.right'] = False

COLOR_Q35 = '#ff7043'
COLOR_Q36_BARTO = '#2e9649'
COLOR_Q36_UD = '#26c6da'
COLOR_Q36_MXFP4 = '#ab47bc'

# Task, Q3.5 Q4_K_M (prev article), Q3.6 bartowski Q4_K_M, Q3.6 UD, Q3.6 MXFP4
tasks = ['Caption avg', 'JSON extract', 'PPE detect']
q35        = [15.56, 5.54, 6.00]   # from prev article
q36_barto  = [16.06, 5.16, 5.91]
q36_ud     = [17.98, 5.72, 6.34]
q36_mxfp4  = [19.19, 5.66, 6.23]

x = np.arange(len(tasks))
w = 0.2

fig, ax = plt.subplots(figsize=(12, 6.5))

b1 = ax.bar(x - 1.5*w, q35,       w, color=COLOR_Q35,        label='Qwen 3.5 Q4_K_M (prev article)', edgecolor='white', linewidth=0.5)
b2 = ax.bar(x - 0.5*w, q36_barto, w, color=COLOR_Q36_BARTO,  label='Qwen 3.6 bartowski Q4_K_M',      edgecolor='white', linewidth=0.5)
b3 = ax.bar(x + 0.5*w, q36_ud,    w, color=COLOR_Q36_UD,     label='Qwen 3.6 Unsloth UD-Q4_K_M',     edgecolor='white', linewidth=0.5)
b4 = ax.bar(x + 1.5*w, q36_mxfp4, w, color=COLOR_Q36_MXFP4,  label='Qwen 3.6 Unsloth MXFP4_MOE',     edgecolor='white', linewidth=0.5)

ax.set_ylabel('Average latency (seconds, lower = faster)', fontsize=11)
ax.set_title('VLM Summary — average latency per task\nEVO-X2 Vulkan b8838, mmproj-F16, JSON/PPE parse rate 100% for all models',
             fontsize=12.5, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(tasks)
ax.grid(axis='y', alpha=0.3)
ax.legend(loc='upper right', fontsize=10, framealpha=0.95)
ax.set_ylim(0, 22)

for bars in [b1, b2, b3, b4]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.25,
                f'{h:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
out = '/home/claude/qwen36-evo-x2/charts/vlm_tasks_summary_q36_evox2.png'
plt.savefig(out, dpi=120, bbox_inches='tight', facecolor='white')
print(f'Saved: {out}')
