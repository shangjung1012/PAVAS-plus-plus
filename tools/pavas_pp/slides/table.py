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
f1 = {}
for k in D:
    dets = om.detect_dir(D[k], ids, 0.03, 0.07); f1[k] = {}
    for c in ids:
        r = np.asarray(hits[c]); tp = om.match(dets[c], r, 0.05); p, q = tp / max(len(dets[c]), 1), tp / max(len(r), 1)
        f1[k][c] = 2 * p * q / max(p + q, 1e-9)
def rms_db(p):
    y, _ = librosa.load(str(p), sr=16000, duration=8.0); r = librosa.feature.rms(y=y, frame_length=512, hop_length=80)[0]
    return 20 * np.log10(r + 1e-6)
def per_hit(db, hs, lo, hi):
    t = np.arange(len(db)) * 80 / 16000; return np.array([db[(t >= h + lo) & (t < h + hi)].max(initial=-120) for h in hs])
judges = []
for kind, p in (('passt', 'clf.pkl'), ('clap', 'clf_clap.pkl')):
    d = pickle.load(open(F / p, 'rb')); judges.append((mp.make_embedder(kind, 'cuda'), d['sc'], d['clf']))
pr = {}
for k in D:
    outs = []
    for emb, sc, clf in judges:
        P = clf.predict_proba(sc.transform(emb([mp.lnorm(mp.load(path(k, c))) for c in ids]))); outs.append(np.asarray(clf.classes_)[P.argmax(1)])
    pr[k] = {c: (str(a), str(b)) for c, a, b in zip(ids, *outs)}
rows = []
for c in ids:
    hs = [h for h in hits[c] if h < 7.8]
    row = {'clip': c, 'mat': lab[c], 'single': c in single, 'n': len(hits[c]), **{f'f1_{k}': round(f1[k][c], 3) for k in D},
           **{f'pred_{k}': pr[k][c] for k in D}}
    if len(hs) >= 4:
        g = per_hit(rms_db(path('gt', c)), hs, -0.02, 0.1); row['gt_range'] = round(float(g.max() - g.min()), 1)
        for k in ('mm', 'pv', 'pp'):
            row[f'r_{k}'] = round(float(np.corrcoef(g, per_hit(rms_db(path(k, c)), hs, 0.0, 0.2))[0, 1]), 2)
    rows.append(row)
json.dump(rows, open('clip_table.json', 'w'), indent=1); print('rows', len(rows))
