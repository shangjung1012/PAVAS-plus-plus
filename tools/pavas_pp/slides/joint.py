"""Pick one clip for pages 5+6: zero-shot MMAudio/PAVAS fail on timing+material, PAVAS's per-hit loudness follows
the real recording better than MMAudio's, and video-only PAVAS++ gets timing and material right."""
import json, pickle, sys
from pathlib import Path
import numpy as np, librosa
T = Path.home() / 'Documents/PAVAS-plus-plus/tools/pavas_pp'
sys.path.insert(0, str(T)); sys.path.insert(0, str(T / 'gh_feas'))
import gh_onset_metrics as om, material_probe as mp
F = Path.home() / 'datasets/greatest_hits/feas'
hits = json.load(open(F / 'gh-test-hits.json')); ids = sorted(hits)
lab = mp.gh_labels(F, None); single = set(open(F / 'ids_single.txt').read().split())
D = {'gt': F / 'gt_audio', 'mm': F / 'gen/gh_mmaudio', 'pv': F / 'gen/gh_pavas', 'pp': F / 'gen7/gh_m3s_v_nolab'}
path = lambda k, c: next(D[k].glob(f'{c}.*'))
def f1s(k):
    dets = om.detect_dir(D[k], ids, 0.03, 0.07); out = {}
    for c in ids:
        r = np.asarray(hits[c]); tp = om.match(dets[c], r, 0.05); p, q = tp / max(len(dets[c]), 1), tp / max(len(r), 1)
        out[c] = 2 * p * q / max(p + q, 1e-9)
    return out
f1 = {k: f1s(k) for k in D}
def rms_db(p):
    y, _ = librosa.load(str(p), sr=16000, duration=8.0); r = librosa.feature.rms(y=y, frame_length=512, hop_length=80)[0]
    return 20 * np.log10(r + 1e-6)
def per_hit(db, hs, lo, hi):
    t = np.arange(len(db)) * 80 / 16000; return np.array([db[(t >= h + lo) & (t < h + hi)].max(initial=-120) for h in hs])
cand = []
for c in ids:
    hs = [h for h in hits[c] if h < 7.8]
    if c not in single or lab[c] == 'objects' or not 8 <= len(hits[c]) <= 20: continue
    if f1['gt'][c] < 0.8 or f1['pp'][c] < 0.6 or max(f1['mm'][c], f1['pv'][c]) > 0.4: continue
    g = per_hit(rms_db(path('gt', c)), hs, -0.02, 0.1)
    if g.max() - g.min() < 6: continue
    r = {k: float(np.corrcoef(g, per_hit(rms_db(path(k, c)), hs, 0.0, 0.2))[0, 1]) for k in ('mm', 'pv', 'pp')}
    if r['pv'] - r['mm'] < 0.2: continue
    cand.append((c, r))
print('timing/strength candidates', len(cand), flush=True)
judges = []
for kind, p in (('passt', 'clf.pkl'), ('clap', 'clf_clap.pkl')):
    d = pickle.load(open(F / p, 'rb')); judges.append((mp.make_embedder(kind, 'cuda'), d['sc'], d['clf']))
cs = [c for c, _ in cand]
def pred(k):
    out = []
    for emb, sc, clf in judges:
        P = clf.predict_proba(sc.transform(emb([mp.lnorm(mp.load(path(k, c))) for c in cs]))); out.append(np.asarray(clf.classes_)[P.argmax(1)])
    return {c: (str(a), str(b)) for c, a, b in zip(cs, *out)}
pr = {k: pred(k) for k in D}
rows = []
for c, r in cand:
    m = lab[c]
    ok = lambda k: all(x == m for x in pr[k][c])
    print(c, m, 'f1', [round(f1[k][c], 2) for k in D], 'r', {k: round(v, 2) for k, v in r.items()}, {k: pr[k][c] for k in D}, flush=True)
    if ok('gt') and ok('pp') and not ok('mm') and not ok('pv'):
        rows.append({'clip': c, 'mat': m, 'n': len(hits[c]), **{f'f1_{k}': round(f1[k][c], 3) for k in D},
                     **{f'r_{k}': round(v, 2) for k, v in r.items()}, **{f'pred_{k}': pr[k][c] for k in D}})
rows.sort(key=lambda x: -(x['f1_pp'] + (x['r_pv'] - x['r_mm'])))
for x in rows[:8]: print(json.dumps(x))
json.dump(rows, open('joint_rows.json', 'w'), indent=1)
