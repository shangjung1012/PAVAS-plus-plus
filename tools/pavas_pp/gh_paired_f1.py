"""Paired clip-level bootstrap of the onset-F1 difference between two runs (same clips, same annotations).

  python gh_paired_f1.py --hits gh-test-hits.json --a name=dir --b name=dir [--tol 0.05] [--n 5000]
Prints F1(a), F1(b), F1(a) - F1(b) with a 95% CI from resampling clips (micro-averaged F1 recomputed per draw).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import gh_onset_metrics as om  # noqa: E402


def counts(d, hits, ids, tol):
    dets = om.detect_dir(d, ids, 0.03, 0.07)
    out = []
    for c in ids:
        ref = np.asarray(hits[c])
        out.append((om.match(dets[c], ref, tol), len(dets[c]), len(ref)))
    return np.array(out, float)


def f1(c):
    tp, nd, nr = c.sum(0)
    p, r = tp / max(nd, 1), tp / max(nr, 1)
    return 2 * p * r / max(p + r, 1e-9)


ap = argparse.ArgumentParser()
ap.add_argument('--hits', required=True)
ap.add_argument('--a', required=True)
ap.add_argument('--b', action='append', required=True)
ap.add_argument('--tol', type=float, default=0.05)
ap.add_argument('--n', type=int, default=5000)
a = ap.parse_args()
hits = json.load(open(a.hits)); ids = sorted(hits)
na, da = a.a.split('=', 1)
ca = counts(da, hits, ids, a.tol)
rng = np.random.default_rng(0)
idx = rng.integers(0, len(ids), (a.n, len(ids)))
for spec in a.b:
    nb, db = spec.split('=', 1)
    cb = counts(db, hits, ids, a.tol)
    diff = np.array([f1(ca[i]) - f1(cb[i]) for i in idx])
    print(f'{na} {f1(ca):.3f} vs {nb} {f1(cb):.3f}: diff {f1(ca) - f1(cb):+.3f} '
          f'[{np.percentile(diff, 2.5):+.3f}, {np.percentile(diff, 97.5):+.3f}]  P(diff<=0)={np.mean(diff <= 0):.4f}', flush=True)
