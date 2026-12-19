import json, pickle, sys
from pathlib import Path
import numpy as np
T = Path.home() / 'Documents/PAVAS-plus-plus/tools/pavas_pp'
sys.path.insert(0, str(T)); sys.path.insert(0, str(T / 'gh_feas'))
import gh_onset_metrics as om, material_probe as mp
F = Path.home() / 'datasets/greatest_hits/feas'
hits = json.load(open(F / 'gh-test-hits.json')); ids = sorted(hits)
lab = mp.gh_labels(F, None); single = set(open(F / 'ids_single.txt').read().split())
def f1s(d):
    dets = om.detect_dir(d, ids, 0.03, 0.07); out = {}
    for c in ids:
        r = np.asarray(hits[c]); tp = om.match(dets[c], r, 0.05); p, q = tp / max(len(dets[c]), 1), tp / max(len(r), 1)
        out[c] = 2 * p * q / max(p + q, 1e-9)
    return out
pp, zs, pv, gt = f1s(F / 'gen7/gh_m3s_v_nolab'), f1s(F / 'gen/gh_mmaudio'), f1s(F / 'gen/gh_pavas'), f1s(F / 'gt_audio')
cand = sorted([c for c in ids if c in single and lab[c] != 'objects' and 8 <= len(hits[c]) <= 20 and gt[c] >= 0.85],
              key=lambda c: -pp[c])[:30]
judges = []
for kind, path in (('passt', 'clf.pkl'), ('clap', 'clf_clap.pkl')):
    d = pickle.load(open(F / path, 'rb')); judges.append((mp.make_embedder(kind, 'cuda'), d['sc'], d['clf']))
def pred(d, cs):
    out = []
    for emb, sc, clf in judges:
        P = clf.predict_proba(sc.transform(emb([mp.lnorm(mp.load(p)) for p in [next(Path(d).glob(f'{c}.*')) for c in cs]])))
        out.append(np.asarray(clf.classes_)[P.argmax(1)])
    return list(zip(*out))
ppp, gtp = pred(F / 'gen7/gh_m3s_v_nolab', cand), pred(F / 'gt_audio', cand)
rows = [(c, lab[c], len(hits[c]), round(gt[c], 2), round(pp[c], 2), round(zs[c], 2), round(pv[c], 2), a, b) for c, a, b in zip(cand, ppp, gtp)]
good = [r for r in rows if all(x == r[1] for x in r[7]) and all(x == r[1] for x in r[8])]
for r in good[:10]: print(r)
json.dump(good, open('teaser_cands.json', 'w'))
