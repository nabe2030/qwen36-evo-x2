#!/usr/bin/env python3
"""VLM caption latency per image, grouped by model."""
import json
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

mpl.rcParams['font.family'] = 'DejaVu Sans'
mpl.rcParams['axes.spines.top'] = False
mpl.rcParams['axes.spines.right'] = False

COLOR_Q36_BARTO = '#2e9649'
COLOR_Q36_UD = '#26c6da'
COLOR_Q36_MXFP4 = '#ab47bc'

def load_caption_latencies(path):
    with open(path) as f:
        d = json.load(f)
    # data['captions'] is a list of {image, latency, tok_s, content, ...}
    out = []
    for item in d['captions']:
        name = item['image']
        # shorten very long filenames for display
        short = name.replace('.jpg', '').replace('20251014-', '').replace('20251017-', '').replace('20260127-', '').replace('20251021-', '')
        short = short.replace('_Youich_Ochiai', '').replace('STech_i_Forum', 'STech_iForum')
        out.append((short, item['latency']))
    return out

bart = load_caption_latencies('/home/claude/qwen36-evo-x2/results/vlm_qwen36_bartowski_q4km.json')
ud   = load_caption_latencies('/home/claude/qwen36-evo-x2/results/vlm_qwen36_unsloth_udq4km.json')
mx   = load_caption_latencies('/home/claude/qwen36-evo-x2/results/vlm_qwen36_unsloth_mxfp4moe.json')

# Images are in the same order across all files
images = [x[0] for x in bart]
barto_lat = [x[1] for x in bart]
ud_lat    = [x[1] for x in ud]
mx_lat    = [x[1] for x in mx]

x = np.arange(len(images))
w = 0.27

fig, ax = plt.subplots(figsize=(14, 6.5))
b1 = ax.bar(x - w, barto_lat, w, color=COLOR_Q36_BARTO, label='bartowski Q4_K_M', edgecolor='white', linewidth=0.5)
b2 = ax.bar(x,     ud_lat,    w, color=COLOR_Q36_UD,    label='Unsloth UD-Q4_K_M', edgecolor='white', linewidth=0.5)
b3 = ax.bar(x + w, mx_lat,    w, color=COLOR_Q36_MXFP4, label='Unsloth MXFP4_MOE', edgecolor='white', linewidth=0.5)

ax.set_ylabel('Latency (seconds, lower = faster)', fontsize=11)
ax.set_title('VLM Caption Generation — Latency per Image\nEVO-X2 Vulkan b8838, mmproj-F16',
             fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(images, rotation=15, ha='right', fontsize=9)
ax.grid(axis='y', alpha=0.3)
ax.legend(loc='upper left', fontsize=10)
ax.set_ylim(0, max(max(barto_lat), max(ud_lat), max(mx_lat)) * 1.15)

# Value labels
for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.2,
                f'{h:.1f}', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
out = '/home/claude/qwen36-evo-x2/charts/vlm_caption_latency_q36_evox2.png'
plt.savefig(out, dpi=120, bbox_inches='tight', facecolor='white')
print(f'Saved: {out}')
