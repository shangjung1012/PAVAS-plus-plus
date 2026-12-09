"""Multi-seed, clip-paired comparison for the final GH table (onset F1@50 + material accuracy per judge).

  python gh_final_seeds.py --hits gh-test-hits.json \
      --method mmaudio_ft=gen7/gh_b1cap,gen7/s1_gh_b1cap,gen7/s2_gh_b1cap --method pavaspp=... \
      --judge passt=final_seeds_passt.json --judge clap=final_seeds_clap.json \
      --ours pavaspp [--ids ids_single.txt] [--out final_seeds.json]

Each method lists one generation directory per seed. Judge files are gh_eval.py outputs that contain a run named
<method>_s<k> (k = position in the --method list) with per-clip 'material_hit'.
Per method: mean +- sd over seeds. Ours vs every other method: difference of the seed-averaged metric, with a 95% CI
from resampling clips (the same clip draw for all seeds and both methods), and P(diff <= 0).
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import gh_onset_metrics as om  # noqa: E402

warnings.filterwarnings('ignore', 'Mean of empty slice')   # clips without a usable material label


def f1(c):  # c: (..., clips, 3) counts tp, n_det, n_ref -> micro F1 over clips
    tp, nd, nr = c[..., 0].sum(-1), c[..., 1].sum(-1), c[..., 2].sum(-1)
    p, r = tp / np.maximum(nd, 1), tp / np.maximum(nr, 1)
    return 2 * p * r / np.maximum(p + r, 1e-9)


ap = argparse.ArgumentParser()
ap.add_argument('--hits', required=True)
ap.add_argument('--method', action='append', required=True, help='name=dir_seed0,dir_seed1,...')
ap.add_argument('--judge', action='append', default=[], help='name=gh_eval output json')
ap.add_argument('--ours', required=True)
ap.add_argument('--ids', default=None)
ap.add_argument('--tol', type=float, default=0.05)
ap.add_argument('--n', type=int, default=5000)
ap.add_argument('--out', default=None)
a = ap.parse_args()
hits = json.load(open(a.hits))
ids = sorted(hits)
if a.ids:
    keep = {l.strip() for l in open(a.ids) if l.strip()}
    ids = [c for c in ids if c in keep]
meth = {}
for spec in a.method:
    n, dd = spec.split('=', 1)
    meth[n] = dd.split(',')
judges = {}
for spec in a.judge:
    n, f = spec.split('=', 1)
    judges[n] = json.load(open(f))['runs']

# timing counts: method -> (seeds, clips, 3)
cnt = {}
for n, dirs in meth.items():
    per = []
    for d in dirs:
        dets = om.detect_dir(d, ids, 0.03, 0.07)
        per.append([(om.match(dets[c], np.asarray(hits[c]), a.tol), len(dets[c]), len(hits[c])) for c in ids])
    cnt[n] = np.array(per, float)
# material hits: judge -> method -> (seeds, clips) with NaN where the clip has no usable label
mat = {}
for j, runs in judges.items():
    mat[j] = {}
    for n, dirs in meth.items():
        rows = []
        for k in range(len(dirs)):
            h = runs[f'{n}_s{k}']['material_hit']
            rows.append([h.get(c, np.nan) for c in ids])
        mat[j][n] = np.array(rows, float)

res = {'n_clips': len(ids), 'seeds': {n: len(d) for n, d in meth.items()}, 'methods': {}, 'paired': {}}
for n in meth:
    r = {'f1_50': [float(x) for x in f1(cnt[n])]}
    for j in judges:
        r[f'mat_{j}'] = [float(np.nanmean(x)) for x in mat[j][n]]
    res['methods'][n] = {k: {'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, 'per_seed': v}
                         for k, v in r.items()}
    print(n, '  '.join(f"{k} {v['mean']:.3f}±{v['sd']:.3f}" for k, v in res['methods'][n].items()), flush=True)

rng = np.random.default_rng(0)
idx = rng.integers(0, len(ids), (a.n, len(ids)))
for n in meth:
    if n == a.ours:
        continue
    out = {}
    # F1: per draw, mean over seeds of micro-F1 on the drawn clips
    fa = np.stack([f1(cnt[a.ours][s][idx]) for s in range(len(meth[a.ours]))]).mean(0)
    fb = np.stack([f1(cnt[n][s][idx]) for s in range(len(meth[n]))]).mean(0)
    d = fa - fb
    pt = float(f1(cnt[a.ours]).mean() - f1(cnt[n]).mean())
    out['f1_50'] = {'diff': pt, 'ci': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], 'p_le0': float(np.mean(d <= 0))}
    for j in judges:
        ha, hb = np.nanmean(mat[j][a.ours], 0), np.nanmean(mat[j][n], 0)   # seed-averaged per-clip hit rate
        ok = ~(np.isnan(ha) | np.isnan(hb))
        ha, hb = ha[ok], hb[ok]
        sub = rng.integers(0, len(ha), (a.n, len(ha)))
        d = ha[sub].mean(1) - hb[sub].mean(1)
        out[f'mat_{j}'] = {'diff': float(ha.mean() - hb.mean()), 'ci': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                           'p_le0': float(np.mean(d <= 0)), 'n': int(ok.sum())}
    res['paired'][f'{a.ours}_vs_{n}'] = out
    print(f'{a.ours} vs {n}: ' + '  '.join(f"{k} {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] p={v['p_le0']:.4f}"
                                          for k, v in out.items()), flush=True)
if a.out:
    Path(a.out).write_text(json.dumps(res, indent=1) + '\n')
