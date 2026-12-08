"""Slide figure for part C: PAVAS physics knobs vs reference changes (PhyAV 16 + Greatest Hits 9 clips).
  python knob_chart.py knob_pa.json knob_gh.json ref_runs.json out_prefix
"""
import json
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

pa, gh, ref = (json.load(open(p)) for p in sys.argv[1:4])
prefix = sys.argv[4]
npa, ngh = len(pa['clips']), len(gh['clips'])


def pooled(get):
    return (get(pa) * npa + get(gh) * ngh) / (npa + ngh)


BLUE, ORANGE = '#257de0', '#f47230'
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'

knobs = [('v025', 'velocity ×0.25'), ('v4', 'velocity ×4'), ('m025', 'mass ×0.25'), ('m4', 'mass ×4'),
         ('mv0', 'mass = velocity = 0')]
left = [(lab, pooled(lambda d, k=k: d['settings'][k]['mean']['mel_l1']), BLUE) for k, lab in knobs]
left += [('different random seed', (ref['pa_seed2']['mel_l1'] * npa + ref['gh_seed2']['mel_l1'] * ngh) / (npa + ngh), ORANGE),
         ('MMAudio instead of PAVAS', pooled(lambda d: d['mel_l1_mmaudio_vs_pavas']), ORANGE)]

gt = np.mean([r['GT'] for r in pa['pairs']])
auto = np.mean([r['PAVAS'] for r in pa['pairs']])
right = [('PAVAS, velocity knob ×4', pa['settings']['v4']['mean']['d_peak'], BLUE),
         ('PAVAS, strong − weak clip', auto, BLUE),
         ('physics: 4× impact speed (≈)', 20 * np.log10(4), ORANGE),
         ('real recording: strong − weak', gt, ORANGE)]

fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), dpi=120, facecolor='white',
                         gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.55))
for ax, rows, title, xlab in [
        (axes[0], left, 'How much does the generated audio change?', 'mean |Δ log-mel| vs. unscaled PAVAS (dB)'),
        (axes[1], right, 'How much louder is the impact?', 'peak level change (dB)')]:
    y = np.arange(len(rows))[::-1]
    vals = [r[1] for r in rows]
    ax.barh(y, vals, height=0.62, color=[r[2] for r in rows], edgecolor='white', linewidth=2)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=12, color=TXT)
    xmax = max(vals) * 1.22
    ax.set_xlim(min(0, min(vals)), xmax)
    for yi, v in zip(y, vals):
        ax.text(v + xmax * 0.012, yi, f'{v:+.2f}' if ax is axes[1] else f'{v:.2f}', va='center', fontsize=12, color=TXT)
    ax.set_title(title, loc='left', fontsize=15, color=TXT, weight='bold', pad=12)
    ax.set_xlabel(xlab, fontsize=11, color=TXT2)
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ['top', 'right', 'left']:
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#bbbbbb')
    ax.tick_params(axis='x', colors=TXT2, labelsize=10)
    ax.tick_params(axis='y', length=0)

from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=BLUE, label='PAVAS (our re-trained checkpoint)'), Patch(color=ORANGE, label='reference')],
           loc='lower center', ncol=2, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 0.045))
fig.text(0.01, 0.005, f'PhyAV-Sound ({npa} clips, 8 strong/weak pairs) + Greatest Hits ({ngh} clips); none in the training set. '
         'Same seed for every knob setting; an identical rerun changes 0.00 dB.', fontsize=9.5, color=TXT2)
fig.subplots_adjust(left=0.17, right=0.97, top=0.88, bottom=0.24)
fig.savefig(prefix + '.png', facecolor='white')
fig.savefig(prefix + '.pdf', facecolor='white')
print('wrote', prefix + '.png')
