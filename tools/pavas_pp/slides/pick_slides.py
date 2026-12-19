"""Pick listening clips for the final 8-min deck (open-slide). Judges: PaSST+LR and CLAP+LR (both GH-trained).
Writes picks + per-clip stats to --out. Runs with ~/.venvs/ghfeas (local GPU)."""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np
T = Path.home() / 'Documents/PAVAS-plus-plus/tools/pavas_pp'
sys.path.insert(0, str(T)); sys.path.insert(0, str(T / 'gh_feas'))
import gh_onset_metrics as om   # noqa: E402
import material_probe as mp     # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
F = Path.home() / 'datasets/greatest_hits/feas'; G7, G = F / 'gen7', F / 'gen'
ev = json.load(open(F / 'gh-test-events.json'))
hits = {c: [e[0] for e in r['events']] for c, r in ev.items()}; ids = sorted(ev)
lab = mp.gh_labels(F, None)
single = set(open(F / 'ids_single.txt').read().split())
RUNS = {'zs': G / 'gh_mmaudio', 'mm': G7 / 'gh_b1cap', 'pv': G7 / 'gh_pavas_lr1_ft', 'pp': G7 / 'gh_m3s_v_nolab',
        'm3': G7 / 'gh_m3', 'm3b': G7 / 'gh_m3b', 'w12': G7 / 'gh_m3b_mg12'}
for m in ('metal', 'wood', 'cloth'):
    RUNS[f'mm_{m}'] = G7 / f'gh_b1cap_txt_{m}'; RUNS[f'pp_{m}'] = G7 / f'gh_m3s_v_w12_evtxt_{m}'


def f1s(d, ref):
    dets = om.detect_dir(d, ids, 0.03, 0.07); out = {}
    for c in ids:
        r = np.asarray(ref[c]); det = dets[c]; tp = om.match(det, r, 0.05)
        p, q = tp / max(len(det), 1), tp / max(len(r), 1); out[c] = 2 * p * q / max(p + q, 1e-9)
    return out


judges = []
for kind, path in (('passt', 'clf.pkl'), ('clap', 'clf_clap.pkl')):
    d = pickle.load(open(F / path, 'rb')); judges.append((mp.make_embedder(kind, 'cuda'), d['sc'], d['clf']))


def preds(d):
    out = []
    for emb, sc, clf in judges:
        X = emb([mp.lnorm(mp.load(Path(d) / f'{c}.flac')) for c in ids])
        P = clf.predict_proba(sc.transform(X)); cls = np.asarray(clf.classes_)
        out.append({c: (str(cls[P[i].argmax()]), {k: float(P[i][j]) for j, k in enumerate(cls)}) for i, c in enumerate(ids)})
    return out


F1 = {k: f1s(d, hits) for k, d in RUNS.items() if '_' not in k}
F1['gt'] = f1s(F / 'gt_audio', hits)
PR = {k: preds(d) for k, d in RUNS.items()}
print('preds done', flush=True)


def ok(k, c, tgt):   # both judges call clip c of run k the target material
    return all(j[c][0] == tgt for j in PR[k])


def p(k, c, tgt):
    return [round(j[c][1].get(tgt, 0.0), 3) for j in PR[k]]


cand = [c for c in ids if c in single and 8 <= len(hits[c]) <= 20 and lab[c] != 'objects']
res = {}
# problem page: GT clean, MMAudio zero-shot off in time and material
pb = sorted([c for c in cand if F1['gt'][c] >= 0.85 and not any(j[c][0] == lab[c] for j in PR['zs'])],
            key=lambda c: F1['zs'][c] - F1['gt'][c])
res['problem'] = [{'clip': c, 'mat': lab[c], 'n': len(hits[c]), 'gt': F1['gt'][c], 'zs': F1['zs'][c],
                   'zs_pred': [j[c][0] for j in PR['zs']]} for c in pb[:5]]
# video-only comparison: PAVAS++ right material (both judges), baselines wrong, biggest timing margin
vo = sorted([c for c in cand if ok('pp', c, lab[c]) and not ok('mm', c, lab[c]) and not ok('pv', c, lab[c])],
            key=lambda c: -(F1['pp'][c] - max(F1['mm'][c], F1['pv'][c])))
res['video_only'] = [{'clip': c, 'mat': lab[c], 'n': len(hits[c]), **{k: round(F1[k][c], 3) for k in ('gt', 'mm', 'pv', 'pp')},
                      'pred_mm': [j[c][0] for j in PR['mm']], 'pred_pv': [j[c][0] for j in PR['pv']]} for c in vo[:6]]
# ablation ladder (annotated contacts): w12 right material, b1cap wrong, big F1 gain b1cap -> m3b
ab = sorted([c for c in cand if ok('w12', c, lab[c]) and not ok('mm', c, lab[c])],
            key=lambda c: -(min(F1['m3b'][c], F1['w12'][c]) - F1['mm'][c]))
res['ablation'] = [{'clip': c, 'mat': lab[c], 'n': len(hits[c]), **{k: round(F1[k][c], 3) for k in ('mm', 'm3', 'm3b', 'w12')},
                    'pred_m3b': [j[c][0] for j in PR['m3b']], 'pred_mm': [j[c][0] for j in PR['mm']]} for c in ab[:6]]
# material swap: one clip where PAVAS++ hits all three targets and caption-only MMAudio hits none
sw = []
for c in [c for c in ids if 6 <= len(hits[c]) and lab[c] not in ('metal', 'wood', 'cloth', 'objects')]:
    if all(ok(f'pp_{m}', c, m) for m in ('metal', 'wood', 'cloth')):
        nmm = sum(ok(f'mm_{m}', c, m) for m in ('metal', 'wood', 'cloth'))
        sw.append((nmm, -min(min(p(f'pp_{m}', c, m)) for m in ('metal', 'wood', 'cloth')), c))
sw.sort()
res['swap'] = [{'clip': c, 'src': lab[c], 'n': len(hits[c]), 'mm_hits': n,
                **{f'p_pp_{m}': p(f'pp_{m}', c, m) for m in ('metal', 'wood', 'cloth')},
                **{f'p_mm_{m}': p(f'mm_{m}', c, m) for m in ('metal', 'wood', 'cloth')}} for n, _, c in sw[:6]]
json.dump(res, open(a.out, 'w'), indent=1); print(json.dumps(res, indent=1))
