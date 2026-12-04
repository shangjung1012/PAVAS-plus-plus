# Pick one representative (a, b) clip pair per showcase group: the pair whose per-source peak differences are
# closest to that group's mean differences (so the demo pair is typical, not cherry-picked), then copy audio.
import json, shutil, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/tmp/shangjung/phyav')
from pair_level import levels
G, E = Path('/tmp/shangjung/phyav'), Path('/tmp/shangjung/eval')
gen = lambda n: E / n / n / 'test-sampled' / '000000000'
SRC = {'GT': G / 'gt_audio', 'MMAudio': gen('pa_mmaudio'), 'PAVAS': gen('pa_pavas'),
       'PAVAS++': gen('pa_pavaspp10'), 'knob': G / 'knob_s4_w1'}
SHOW = sys.argv[1].split(',')
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
res = json.load(open(G / 'pair_level_knob.json'))
gm = {'GT': 'GT', 'MMAudio': 'MMAudio', 'PAVAS': 'PAVAS', 'PAVAS++': 'PAVAS++', 'knob': 'PP_s4w1'}
meta = {r[0]: dict(gid=r[1], side=r[2], dur=float(r[4])) for r in (l.rstrip('\n').split('\t') for l in list(open(G / 'pa-meta.tsv'))[1:])}
fp = lambda d, i: next(d / f'{i}{e}' for e in ('.flac', '.wav') if (d / f'{i}{e}').exists())
picks = []
for g in SHOW:
    gid = next(x for x in res['GT']['groups'] if x.endswith(g))
    ids = {s: [i for i, m in meta.items() if m['gid'] == gid and m['side'] == s] for s in 'ab'}
    pk = {(s, i): levels(fp(d, i), meta[i]['dur'])[0] for s, d in SRC.items() for side in 'ab' for i in ids[side]}
    best = None
    for ia in ids['a']:
        for ib in ids['b']:
            cost = sum(abs((pk[(s, ib)] - pk[(s, ia)]) - res[gm[s]]['groups'][gid]['peak']) * (2 if s in ('GT', 'knob') else 1) for s in SRC)
            if best is None or cost < best[0]:
                best = (cost, ia, ib)
    _, ia, ib = best
    row = dict(gid=gid, a=ia, b=ib, dur_a=meta[ia]['dur'], dur_b=meta[ib]['dur'],
               peak={s: [pk[(s, ia)], pk[(s, ib)]] for s in SRC},
               group={s: res[gm[s]]['groups'][gid]['peak'] for s in SRC}, n=res['GT']['groups'][gid]['n'])
    for s, d in SRC.items():
        for i in (ia, ib):
            p = fp(d, i).resolve(); shutil.copy(p, OUT / f'{s}__{i}{p.suffix}')
    picks.append(row)
    print(g, ia[-6:], ib[-6:], {s: round(v[1] - v[0], 1) for s, v in row['peak'].items()}, {s: round(v, 1) for s, v in row['group'].items()}, flush=True)
(OUT / 'picks.json').write_text(json.dumps(picks, indent=1))
