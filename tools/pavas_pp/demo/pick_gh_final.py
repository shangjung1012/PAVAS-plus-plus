"""Pick listening examples for the final MMAudio vs PAVAS vs PAVAS++ page (all fine-tuned on GH).

  timing  clips (>= 8 contacts) where label-free PAVAS++ (gh_m3s_v_nolab) beats the better of MMAudio-ft
          (gh_b1cap) and PAVAS-ft (gh_pavas_lr1_ft) by the largest per-clip onset F1 margin
  shift   clips where PAVAS++ with annotated contacts follows both the original and the shifted times
  swap    per target material: clips of another material where both judges call the PAVAS++ video-only w=12
          swap (gh_m3s_v_w12_evtxt_<m>) the target and call neither caption-only baseline swap the target
  python pick_gh_final.py --feas ~/datasets/greatest_hits/feas --out picks_final.json
"""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np
T = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(T)); sys.path.insert(0, str(T / 'gh_feas'))
import gh_onset_metrics as om   # noqa: E402
import material_probe as mp     # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument('--feas', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
F = Path(a.feas).expanduser(); G7 = F / 'gen7'
PV = 'gh_pavas_lr1_ft'   # PAVAS in the paper's setting (phys_lr_mult=1): the PAVAS row of the final table
ev = json.load(open(F / 'gh-test-events.json'))
hits = {c: [e[0] for e in r['events']] for c, r in ev.items()}; ids = sorted(ev)
lab = mp.gh_labels(F, None)


def clip_f1(d, ref_hits):
    dets = om.detect_dir(d, ids, 0.03, 0.07); out = {}
    for c in ids:
        ref = np.asarray(ref_hits[c]); det = dets[c]; tp = om.match(det, ref, 0.05)
        p, r = tp / max(len(det), 1), tp / max(len(ref), 1); out[c] = 2 * p * r / max(p + r, 1e-9)
    return out


f = {k: clip_f1(G7 / d, hits) for k, d in {'mm': 'gh_b1cap', 'pv': PV, 'pp': 'gh_m3s_v_nolab', 'given': 'gh_m3b', 'm3': 'gh_m3'}.items()}
cand = sorted([c for c in ids if len(hits[c]) >= 8], key=lambda c: -(f['pp'][c] - max(f['mm'][c], f['pv'][c])))
timing, seen = [], set()
for c in cand:
    if lab[c] in seen: continue
    seen.add(lab[c]); timing.append(c)
    if len(timing) == 3: break
sh = {c: [t + 0.25 for t in hits[c] if t + 0.25 < 8.0] for c in ids}
fs = clip_f1(G7 / 'gh_m3_shift25', sh)
shift = sorted([c for c in ids if 5 <= len(hits[c]) <= 12 and c not in timing], key=lambda c: -min(fs[c], f['m3'][c]))[:2]
judges = []
for kind, path in (('passt', 'clf.pkl'), ('clap', 'clf_clap.pkl')):
    d = pickle.load(open(F / path, 'rb')); judges.append((mp.make_embedder(kind, 'cuda'), d['sc'], d['clf']))


def probs(d, tgt, clips):
    out = []
    for emb, sc, clf in judges:
        P = clf.predict_proba(sc.transform(emb([mp.lnorm(mp.load(Path(d) / f'{c}.flac')) for c in clips])))
        cls = list(clf.classes_); out.append((P[:, cls.index(tgt)], np.asarray(cls)[P.argmax(1)]))
    return out


swap, used = [], set(timing) | set(shift)
for tgt in ('metal', 'wood', 'cloth', 'rock'):
    clips = [c for c in ids if lab[c] not in (tgt, 'objects') and len(hits[c]) >= 6]
    mm = probs(G7 / f'gh_b1cap_txt_{tgt}', tgt, clips); pv = probs(G7 / f'{PV}_txt_{tgt}', tgt, clips)
    pp = probs(G7 / f'gh_m3s_v_w12_evtxt_{tgt}', tgt, clips)
    ok = [i for i in range(len(clips)) if all(j[1][i] == tgt for j in pp) and all(j[1][i] != tgt for j in mm + pv)]
    ok.sort(key=lambda i: -min(j[0][i] for j in pp))
    print(tgt, f'{len(ok)}/{len(clips)} pass', flush=True)
    srcs = {s['source'] for s in swap}
    pick = next((i for i in ok if clips[i] not in used and lab[clips[i]] not in srcs), None) or next((i for i in ok if clips[i] not in used), None)
    if pick is not None:
        c = clips[pick]; used.add(c)
        swap.append({'clip': c, 'source': lab[c], 'target': tgt, 'p_pp': [float(j[0][pick]) for j in pp],
                     'p_mm': [float(j[0][pick]) for j in mm], 'p_pv': [float(j[0][pick]) for j in pv]})
res = {'timing': [{'clip': c, 'material': lab[c], 'n': len(hits[c]), **{k: round(f[k][c], 3) for k in ('mm', 'pv', 'pp', 'given')}} for c in timing],
       'shift': [{'clip': c, 'material': lab[c], 'n': len(hits[c])} for c in shift], 'swap': swap}
json.dump(res, open(a.out, 'w'), indent=1); print(json.dumps(res, indent=1))
