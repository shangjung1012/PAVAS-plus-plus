"""Pick the clearest examples for the Greatest Hits listening page from per-clip objective scores.

  timing  clips (>= 8 contacts) with the largest onset-F1 gain of M3s over B1 and of M3b over MMAudio
  shift   clips (5-12 contacts) where the shifted run matches the shifted times and the normal run the original
  swap    per target material: clips of another material where BOTH judges (PaSST, CLAP) call the M3b w=12 and
          w=18 outputs the target, neither calls the caption-only output the target; ranked by the lower of the
          two judges' target probability at w=12

  python pick_gh_demo.py --feas ~/datasets/greatest_hits/feas --out picks.json
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

T = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(T)); sys.path.insert(0, str(T / 'gh_feas'))
import gh_onset_metrics as om   # noqa: E402
import material_probe as mp     # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--feas', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
F = Path(a.feas).expanduser(); G7, G = F / 'gen7', F / 'gen'
ev = json.load(open(F / 'gh-test-events.json'))
hits = {c: [e[0] for e in r['events']] for c, r in ev.items()}
ids = sorted(ev)
lab = mp.gh_labels(F, None)


def clip_f1(d, ref_hits):
    dets = om.detect_dir(d, ids, 0.03, 0.07)
    out = {}
    for c in ids:
        ref = np.asarray(ref_hits[c]); det = dets[c]
        tp = om.match(det, ref, 0.05)
        p, r = tp / max(len(det), 1), tp / max(len(ref), 1)
        out[c] = 2 * p * r / max(p + r, 1e-9)
    return out


# ---- timing
f = {k: clip_f1(d, hits) for k, d in {'mmaudio': G / 'gh_mmaudio', 'b1': G7 / 'gh_b1', 'm3s': G7 / 'gh_m3s',
                                      'm3b': G7 / 'gh_m3b', 'm3': G7 / 'gh_m3'}.items()}
cand = [c for c in ids if len(hits[c]) >= 8]
cand.sort(key=lambda c: -((f['m3s'][c] - f['b1'][c]) + (f['m3b'][c] - f['mmaudio'][c])))
timing, seen = [], set()
for c in cand:                                   # one clip per source video and per material
    if lab[c] in seen:
        continue
    seen.add(lab[c]); timing.append(c)
    if len(timing) == 3:
        break
# ---- shift
sh = {c: [t + 0.25 for t in hits[c] if t + 0.25 < 8.0] for c in ids}
fs = clip_f1(G7 / 'gh_m3_shift25', sh)
cand = [c for c in ids if 5 <= len(hits[c]) <= 12 and c not in timing]
cand.sort(key=lambda c: -min(fs[c], f['m3'][c]))
shift = cand[:2]
# ---- swap
judges = []
for kind, path in (('passt', 'clf.pkl'), ('clap', 'clf_clap.pkl')):
    d = pickle.load(open(F / path, 'rb'))
    judges.append((mp.make_embedder(kind, 'cuda'), d['sc'], d['clf']))


def probs(d, tgt, clips):
    out = []
    for emb, sc, clf in judges:
        P = clf.predict_proba(sc.transform(emb([mp.lnorm(mp.load(Path(d) / f'{c}.flac')) for c in clips])))
        cls = list(clf.classes_)
        out.append((P[:, cls.index(tgt)], np.asarray(cls)[P.argmax(1)]))
    return out


swap, used = [], set(timing) | set(shift)
for tgt in ('metal', 'wood', 'cloth', 'rock'):
    clips = [c for c in ids if lab[c] != tgt and lab[c] != 'objects' and len(hits[c]) >= 6]
    cap = probs(G7 / f'gh_b1cap_txt_{tgt}', tgt, clips)
    w12 = probs(G7 / f'gh_m3b_mg12_evtxt_{tgt}', tgt, clips)
    w18 = probs(G7 / f'gh_m3b_mg18_evtxt_{tgt}', tgt, clips)
    ok = [i for i in range(len(clips))
          if all(j[1][i] == tgt for j in w12) and all(j[1][i] == tgt for j in w18) and all(j[1][i] != tgt for j in cap)]
    ok.sort(key=lambda i: -min(j[0][i] for j in w12))
    print(tgt, f'{len(ok)}/{len(clips)} clips pass', flush=True)
    srcs = {s['source'] for s in swap}
    pick = next((i for i in ok if clips[i] not in used and lab[clips[i]] not in srcs), None)
    if pick is None:
        pick = next((i for i in ok if clips[i] not in used), None)
    if pick is not None:
        c = clips[pick]; used.add(c)
        swap.append({'clip': c, 'source': lab[c], 'target': tgt,
                     'p_w12': [float(j[0][pick]) for j in w12], 'p_caption': [float(j[0][pick]) for j in cap]})
res = {'timing': [{'clip': c, 'material': lab[c], 'n': len(hits[c]), **{k: round(f[k][c], 3) for k in ('mmaudio', 'b1', 'm3s', 'm3b')}}
                  for c in timing],
       'shift': [{'clip': c, 'material': lab[c], 'n': len(hits[c]), 'f1_shifted': round(fs[c], 3), 'f1_original': round(f['m3'][c], 3)}
                 for c in shift],
       'swap': swap}
json.dump(res, open(a.out, 'w'), indent=1)
print(json.dumps(res, indent=1))
