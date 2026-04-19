#!/usr/bin/env python3
"""llama-bench chart: pp2048 / tg32 for 3 Qwen 3.6 quantizations + Qwen 3.5 reference."""
import matplotlib.pyplot as plt
import matplotlib as mpl

# --- Style (match gemma4-vs-qwen35-evo-x2 series) ---
mpl.rcParams['font.family'] = 'DejaVu Sans'
mpl.rcParams['axes.spines.top'] = False
mpl.rcParams['axes.spines.right'] = False

# --- Color palette ---
COLOR_Q35 = '#ff7043'        # Qwen 3.5 (orange, unchanged from prior article)
COLOR_Q36_BARTO = '#2e9649'  # Qwen 3.6 bartowski Q4_K_M (green)
COLOR_Q36_UD = '#26c6da'     # Qwen 3.6 Unsloth UD-Q4_K_M (cyan)
COLOR_Q36_MXFP4 = '#ab47bc'  # Qwen 3.6 Unsloth MXFP4_MOE (purple)

# --- Data ---
labels = [
    'Qwen 3.5\nQ4_K_M\n(prev article)',
    'Qwen 3.6\nbartowski\nQ4_K_M',
    'Qwen 3.6\nUnsloth\nUD-Q4_K_M',
    'Qwen 3.6\nUnsloth\nMXFP4_MOE',
]
colors = [COLOR_Q35, COLOR_Q36_BARTO, COLOR_Q36_UD, COLOR_Q36_MXFP4]

pp2048 = [730, 625, 642, 815]   # Qwen 3.5 from prev article (b8672), others today (b8838)
tg32   = [72.9, 67.5, 60.9, 50.8]

# --- Figure ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('EVO-X2 (Vulkan b8838) — llama-bench  Qwen 3.5 vs Qwen 3.6 quantizations',
             fontsize=14, fontweight='bold', y=1.02)

# pp2048
bars1 = ax1.bar(labels, pp2048, color=colors, edgecolor='white', linewidth=0.5)
ax1.set_title('Prompt Processing (pp2048)', fontsize=12, fontweight='bold')
ax1.set_ylabel('tok/s')
ax1.set_ylim(0, max(pp2048) * 1.18)
ax1.grid(axis='y', alpha=0.3)
for bar, v in zip(bars1, pp2048):
    ax1.text(bar.get_x() + bar.get_width()/2, v + max(pp2048) * 0.015,
             f'{v:,}', ha='center', va='bottom', fontweight='bold', fontsize=11)

# tg32
bars2 = ax2.bar(labels, tg32, color=colors, edgecolor='white', linewidth=0.5)
ax2.set_title('Token Generation (tg32)', fontsize=12, fontweight='bold')
ax2.set_ylabel('tok/s')
ax2.set_ylim(0, max(tg32) * 1.18)
ax2.grid(axis='y', alpha=0.3)
for bar, v in zip(bars2, tg32):
    ax2.text(bar.get_x() + bar.get_width()/2, v + max(tg32) * 0.015,
             f'{v:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

plt.tight_layout()
out = '/home/claude/qwen36-evo-x2/charts/llama_bench_q36_evox2.png'
plt.savefig(out, dpi=120, bbox_inches='tight', facecolor='white')
print(f'Saved: {out}')
