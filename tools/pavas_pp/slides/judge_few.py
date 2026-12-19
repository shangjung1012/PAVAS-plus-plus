import json, pickle, sys
from pathlib import Path
import numpy as np
T = Path.home() / 'Documents/PAVAS-plus-plus/tools/pavas_pp'
sys.path.insert(0, str(T)); sys.path.insert(0, str(T / 'gh_feas'))
import gh_onset_metrics as om, material_probe as mp
F = Path.home() / 'datasets/greatest_hits/feas'; G7, G = F / 'gen7', F / 'gen'
ev = json.load(open(F / 'gh-test-events.json')); hits = {c: [e[0] for e in r['events']] for c, r in ev.items()}
jobs = json.load(open(sys.argv[1]))
judges = []
for kind, path in (('passt', 'clf.pkl'), ('clap', 'clf_clap.pkl')):
    d = pickle.load(open(F / path, 'rb')); judges.append((mp.make_embedder(kind, 'cuda'), d['sc'], d['clf']))
out = {}
for name, src, cid in jobs:
    p = F / 'gt_audio' / f'{cid}.wav' if src == 'gt' else next((Path(src).expanduser() / f'{cid}{e}') for e in ('.flac', '.wav') if (Path(src).expanduser() / f'{cid}{e}').exists())
    pr = []
    for emb, sc, clf in judges:
        P = clf.predict_proba(sc.transform(emb([mp.lnorm(mp.load(p))])))[0]; pr.append(str(np.asarray(clf.classes_)[P.argmax()]))
    det = om.detect(str(p), 0.03, 0.07); ref = np.asarray(hits[cid]); tp = om.match(det, ref, 0.05)
    P_, R_ = tp / max(len(det), 1), tp / max(len(ref), 1)
    out[name] = {'pred': pr, 'f1': round(2 * P_ * R_ / max(P_ + R_, 1e-9), 3)}
    print(name, out[name], flush=True)
json.dump(out, open(sys.argv[2], 'w'), indent=1)
