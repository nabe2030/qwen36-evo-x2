#!/usr/bin/env python3
"""Long context scaling chart: pp512/pp4096/pp16384 for 3 Qwen 3.6 quantizations."""
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['font.family'] = 'DejaVu Sans'
mpl.rcParams['axes.spines.top'] = False
mpl.rcParams['axes.spines.right'] = False

COLOR_Q36_BARTO = '#2e9649'
COLOR_Q36_UD = '#26c6da'
COLOR_Q36_MXFP4 = '#ab47bc'
COLOR_DGX_REF = '#9e9e9e'  # gray for DGX Spark reference

ctx = [512, 4096, 16384]

# EVO-X2 Vulkan b8838 (today)
barto = [1016.9, 637.6, 636.0]
ud    = [1021.5, 626.3, 612.6]
mxfp4 = [955.0, 627.4, 617.5]

# DGX Spark CUDA b8672 (yesterday's article, MXFP4_MOE)
dgx_mxfp4 = [2268.44, 2291.70, 2214.62]

fig, ax = plt.subplots(figsize=(12, 6.5))

ax.plot(ctx, barto, 'o-', color=COLOR_Q36_BARTO, linewidth=2.5, markersize=10,
        label='Qwen 3.6 bartowski Q4_K_M (EVO-X2 Vulkan)')
ax.plot(ctx, ud, 's-', color=COLOR_Q36_UD, linewidth=2.5, markersize=10,
        label='Qwen 3.6 Unsloth UD-Q4_K_M (EVO-X2 Vulkan)')
ax.plot(ctx, mxfp4, '^-', color=COLOR_Q36_MXFP4, linewidth=2.5, markersize=10,
        label='Qwen 3.6 Unsloth MXFP4_MOE (EVO-X2 Vulkan)')
ax.plot(ctx, dgx_mxfp4, 'd--', color=COLOR_DGX_REF, linewidth=2, markersize=9,
        label='Qwen 3.6 MXFP4_MOE on DGX Spark CUDA (reference)', alpha=0.8)

ax.set_xscale('log')
ax.set_xticks(ctx)
ax.set_xticklabels([str(c) for c in ctx])
ax.set_xlabel('Prompt length (tokens)', fontsize=12)
ax.set_ylabel('tok/s  (higher = faster)', fontsize=12)
ax.set_title('Long Context Scaling — pp@512/4096/16384\nEVO-X2 Vulkan vs DGX Spark CUDA reference',
             fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.legend(loc='center right', fontsize=10, framealpha=0.95)
ax.set_ylim(0, max(dgx_mxfp4) * 1.1)

# Add degradation annotations
ax.annotate(f'-{(1-barto[2]/barto[0])*100:.0f}%',
            xy=(ctx[2], barto[2]), xytext=(12000, barto[2] + 100),
            fontsize=10, color=COLOR_Q36_BARTO, fontweight='bold')
ax.annotate(f'DGX: -{(1-dgx_mxfp4[2]/dgx_mxfp4[0])*100:.1f}%',
            xy=(ctx[2], dgx_mxfp4[2]), xytext=(8000, dgx_mxfp4[2] + 100),
            fontsize=10, color=COLOR_DGX_REF, fontweight='bold')

plt.tight_layout()
out = '/home/claude/qwen36-evo-x2/charts/longctx_scaling_q36_evox2.png'
plt.savefig(out, dpi=120, bbox_inches='tight', facecolor='white')
print(f'Saved: {out}')
