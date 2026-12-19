"""One-shot Greatest Hits evaluation of generated audio: contact timing + material.

  timing    onset F1 at +-50 / +-100 ms against the annotated events (gh_onset_metrics.py), chance, best shift
  material  share of clips a held-out classifier (PaSST embedding + logistic regression fitted on real GH
            train audio, loudness-normalised; gh_feas/material_probe.py --clf) assigns to the clip's material
  swap      for a run generated with every clip's material replaced by <target>: share classified as <target>
            among clips of another material, and the same share for a reference run (base rate) -> net flip

  python tools/pavas_pp/gh_eval.py --pp <dir with gh-test.tsv, gh-test-hits.json, gt_audio/> --clf clf.pkl \
      --run mmaudio=<dir> --run b1=<dir> [--swap b1:metal=<dir> ...] [--base b1] --out gh_eval.json
Runs are directories of <clip_id>.flac|wav. Needs librosa, hear21passt, scikit-learn (local venv ghfeas).
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / 'gh_feas'))
import gh_onset_metrics as om   # noqa: E402
import material_probe as mp     # noqa: E402


def find(d, cid):
    return next((Path(d) / f'{cid}{e}' for e in ('.flac', '.wav') if (Path(d) / f'{cid}{e}').exists()), None)


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float('nan')] * 2
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pp', required=True)
    ap.add_argument('--clf', required=True)
    ap.add_argument('--run', action='append', default=[], help='name=dir (original materials)')
    ap.add_argument('--swap', action='append', default=[],
                    help='name[@base]:target=dir (material replaced by target); base run defaults to name')
    ap.add_argument('--base', default=None, help='run whose predictions give the swap base rate (default: same name)')
    ap.add_argument('--split', default='test')
    ap.add_argument('--embed', default='passt', choices=['passt', 'clap'], help='embedding the classifier was fit on')
    ap.add_argument('--no_timing', action='store_true', help='material / swap scores only')
    ap.add_argument('--ids', default=None, help='file of clip ids: score only these clips')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    pp = Path(a.pp)
    hits = json.load(open(pp / f'gh-{a.split}-hits.json'))
    ids = sorted(hits)
    if a.ids:
        keep = {l.strip() for l in open(a.ids) if l.strip()}
        ids = [c for c in ids if c in keep]
        hits = {c: hits[c] for c in ids}
    lab = mp.gh_labels(pp, None)
    if a.clf.endswith('.npz'):   # version-independent export: StandardScaler + LogisticRegression parameters
        z = np.load(a.clf)
        classes = [str(c) for c in z['classes']]

        class _Clf:
            def predict(self, X):
                return np.asarray(classes)[np.argmax(X @ z['coef'].T + z['intercept'], 1)]

        class _Sc:
            def transform(self, X):
                return (X - z['mean']) / z['scale']
        sc, clf = _Sc(), _Clf()
    else:
        d = pickle.load(open(a.clf, 'rb'))
        sc, clf, classes = d['sc'], d['clf'], d['classes']
    emb = mp.make_embedder(a.embed, 'cuda')
    cache = {}

    def predict(dirpath):
        if dirpath not in cache:
            ok = [c for c in ids if find(dirpath, c) is not None]
            q = clf.predict(sc.transform(emb([mp.lnorm(mp.load(find(dirpath, c))) for c in ok])))
            cache[dirpath] = dict(zip(ok, q))
        return cache[dirpath]

    rng = np.random.default_rng(0)
    sh = list(ids)
    while any(x == y for x, y in zip(ids, sh)):
        rng.shuffle(sh)
    perm = dict(zip(ids, sh))
    res = {'classes': classes, 'runs': {}, 'swaps': {}}
    dirs = {}
    for spec in ['GT=' + str(pp / 'gt_audio')] + a.run:
        name, dd = spec.split('=', 1)
        dirs[name] = dd
        pr = predict(dd)
        okc = [c for c in pr if lab.get(c) in classes]
        hit = [pr[c] == lab[c] for c in okc]
        per_clip = {c: int(h) for c, h in zip(okc, hit)}   # for paired / multi-seed bootstrap (gh_final_seeds.py)
        if a.no_timing:
            res['runs'][name] = {'material_acc': float(np.mean(hit)), 'material_acc_ci': boot_ci(hit), 'material_n': len(okc),
                                 'material_hit': per_clip}
            print(f"{name:14s} material {np.mean(hit):.3f}", flush=True)
            continue
        dets = om.detect_dir(dd, ids, 0.03, 0.07)
        s50, s100 = om.score(dets, hits, 0.05), om.score(dets, hits, 0.1)
        bs = om.best_shift(dets, hits, 0.05)
        res['runs'][name] = {
            'n': len(dets), 'f1_50': s50['f1'], 'p_50': s50['precision'], 'r_50': s50['recall'], 'f1_100': s100['f1'],
            'chance_f1_50': om.score(dets, hits, 0.05, perm=perm)['f1'], 'best_shift_ms': bs * 1000,
            'f1_50_best_shift': om.score(dets, hits, 0.05, bs)['f1'],
            'detections_per_hit': s50['detections'] / max(1, s50['hits']),
            'material_acc': float(np.mean(hit)), 'material_acc_ci': boot_ci(hit), 'material_n': len(okc),
            'material_hit': per_clip}
        r = res['runs'][name]
        print(f"{name:14s} n={r['n']:3d}  F1@50 {r['f1_50']:.3f}  F1@100 {r['f1_100']:.3f}  chance {r['chance_f1_50']:.3f}  "
              f"shift {r['best_shift_ms']:+.0f} ms  det/hit {r['detections_per_hit']:.2f}  "
              f"material {r['material_acc']:.3f} [{r['material_acc_ci'][0]:.3f}, {r['material_acc_ci'][1]:.3f}]", flush=True)
    for spec in a.swap:
        key, dd = spec.split('=', 1)
        name, tgt = key.split(':')
        name, _, bname = name.partition('@')
        base = predict(dirs[bname or a.base or name])
        key = f'{name}:{tgt}'
        pr = predict(dd)
        cl = [c for c in pr if lab.get(c) != tgt and c in base]
        f = np.array([pr[c] == tgt for c in cl], float)
        b = np.array([base[c] == tgt for c in cl], float)
        res['swaps'][key] = {'n': len(cl), 'flip': float(f.mean()), 'base': float(b.mean()), 'net': float((f - b).mean()),
                             'net_ci': boot_ci(f - b)}
        s = res['swaps'][key]
        print(f"swap {key:16s} n={s['n']:3d}  flip {s['flip']:.3f}  base {s['base']:.3f}  net {s['net']:+.3f} "
              f"[{s['net_ci'][0]:+.3f}, {s['net_ci'][1]:+.3f}]", flush=True)
    by = {}
    for key, s in res['swaps'].items():
        by.setdefault(key.split(':')[0], []).append(s['net'])
    res['swap_net_mean'] = {k: float(np.mean(v)) for k, v in by.items()}
    if by:
        print('mean net flip:', {k: round(v, 3) for k, v in res['swap_net_mean'].items()})
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
