"""Render exact primary summary values into a shareable static research figure."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('results', type=Path)
args = parser.parse_args()
data = json.loads((args.results / 'summary.json').read_text())['cells']
contexts = [128, 256, 1024, 4096]
entries = ['liquid-original', 'liquid-combined', 'gru-original', 'gqa-original']
labels = ['COG original', 'COG optimized', 'GRU unchanged', 'Attention unchanged']
colors = ['#C66B2E', '#176B9B', '#318568', '#7C62A3']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(2, 1, figsize=(9, 9.2), layout='constrained')
x = np.arange(4)
width = .19
for j, (entry, label, color) in enumerate(zip(entries, labels, colors)):
    values = [data[f'{entry}/{context}']['decode_ms']['median'] for context in contexts]
    axes[0].bar(x + (j - 1.5)*width, values, width, color=color, label=label)
axes[0].set_xticks(x, [f'{c:,}' for c in contexts])
axes[0].set_xlabel('Prompt tokens')
axes[0].set_ylabel('Median CPU decode (ms/token)')
axes[0].set_title('CPU decode latency by prompt length', loc='left', weight='bold')
axes[0].grid(axis='y', alpha=.18); axes[0].set_axisbelow(True)
axes[0].legend(ncol=2, frameon=False, fontsize=10)
for entry, label, color in zip(entries, labels, colors):
    values = [data[f'{entry}/{context}']['storage']['after_prefill']['unique_storage_bytes']/1024 for context in contexts]
    axes[1].plot(x, values, color=color, marker='o', linewidth=2.4, label=label)
    axes[1].annotate(f'{values[-1]:,.1f} KiB', (x[-1], values[-1]), xytext=(7, 0),
                     textcoords='offset points', va='center', color=color, fontsize=10)
axes[1].set_xticks(x, [f'{c:,}' for c in contexts]); axes[1].set_xlim(-.1, 3.7)
axes[1].set_xlabel('Prompt tokens')
axes[1].set_ylabel('Retained tensor backing (KiB, log scale)')
axes[1].set_yscale('log')
axes[1].set_title('Compaction removes prompt-sized retained allocations', loc='left', weight='bold')
axes[1].grid(axis='y', which='both', alpha=.18)
fig.suptitle('COG-EFFICIENCY-002 · checkpoint-backed CPU comparison\n'
             'FP32 · batch 1 · 2 threads · 3 trained seeds · 10 repetitions',
             fontsize=14, weight='bold')
fig.supxlabel('COG is the Liquid-style hybrid. Storage is not process RAM. GPU and energy untested.', fontsize=10)
fig.savefig(args.results / 'comparison.png', dpi=180, facecolor='white')
fig.savefig(args.results / 'comparison.svg', facecolor='white')
svg = args.results / 'comparison.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
print(args.results / 'comparison.png')
