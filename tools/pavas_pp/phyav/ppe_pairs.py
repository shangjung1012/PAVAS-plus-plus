# Per group: what PPE saw on side a vs b (objects, peak speed, mass, peak momentum), vs GT level difference.
import csv, json, glob, os, sys, collections
import numpy as np
G = '/tmp/shangjung/phyav'
meta = list(csv.DictReader(open(f'{G}/pa-meta.tsv'), delimiter='\t'))
gt = json.load(open(f'{G}/pair_level.json'))['GT']['groups']
def clip(i):
    objs, vmax, mom = collections.Counter(), 0.0, 0.0
    try: mass = json.load(open(f'{G}/ppe/mass/{i}/mass_estimation.json'))
    except Exception: return None
    ms = {}
    for k, v in (mass.get('result') or mass.get('masses') or {}).items() if isinstance(mass, dict) else []:
        try: ms[k] = float(v['weight_kg'] if isinstance(v, dict) else v)
        except Exception: pass
    for f in glob.glob(f'{G}/ppe/velocity/{i}/*/speeds/instant_speeds.csv'):
        for r in csv.DictReader(open(f)):
            s = float(r['speed_mps']); objs[r['text_prompt']] += 0
            vmax = max(vmax, s); mom = max(mom, s * ms.get(r['text_prompt'], 0.0))
            objs[r['text_prompt']] = 1
    return dict(objs=list(objs), v=vmax, m=sum(ms.values()), p=mom, mkeys=list(ms))
rows = collections.defaultdict(lambda: {'a': [], 'b': []})
for r in meta:
    c = clip(r['id'])
    if c: rows[r['gid']][r['side']].append(c)
print(f'{"group":22s} {"GT dB":>6s} | {"n a/b":>6s} {"v dB":>6s} {"m dB":>6s} {"p dB":>6s} | objects a / b')
for gid, s in sorted(rows.items(), key=lambda x: x[0]):
    f = lambda side, k: np.mean([c[k] for c in s[side]] or [np.nan])
    db = lambda k: 20 * np.log10((f('b', k) + 1e-3) / (f('a', k) + 1e-3))
    top = lambda side: ','.join(o for o, _ in collections.Counter(o for c in s[side] for o in c['objs']).most_common(2))
    print(f'{gid:22s} {gt[gid]["peak"]:+6.1f} | {len(s["a"]):2d}/{len(s["b"]):2d} {db("v"):+6.1f} {db("m"):+6.1f} {db("p"):+6.1f} | {top("a")} / {top("b")}')
k = json.load(open(glob.glob(f'{G}/ppe/mass/*/mass_estimation.json')[0])); print('mass json keys', list(k)[:8])
