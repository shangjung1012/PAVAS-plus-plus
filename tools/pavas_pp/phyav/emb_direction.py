"""Embedding-space direction test (a CPRS-like check that sees more than level and brightness).
Per PhyAV group, the real change from the weaker to the stronger condition is
    d_GT = mean emb(GT, strong side) - mean emb(GT, weak side)
and for a method that renders the strong side with run S and the weak side with run W
    composite : d = mean emb(S, strong side) - mean emb(W, weak side)          (what a viewer of the pair hears)
    edit      : e = mean over all clips of the group [emb(S, clip) - emb(W, clip)] (what the control itself adds)
Score = cos(d or e, d_GT), averaged over groups with >= 10 clips per side. Ceiling = GT split-half cosine.
Embeddings from av-benchmark (raw audio and loudness-normalised copies).
  python emb_direction.py
"""
import csv, json
import numpy as np, torch
G = '/tmp/shangjung/phyav'; EMB = f'{G}/emb'
strong_a = {'m01_c03_t08_s02_g008'}
meta = list(csv.DictReader(open(f'{G}/pa-meta.tsv'), delimiter='\t'))
for r in meta:
    r['strong'] = (r['side'] == 'a') == (r['gid'] in strong_a)
groups = sorted({r['gid'] for r in meta})
cnt = {g: [sum(1 for r in meta if r['gid'] == g and r['strong'] == s) for s in (True, False)] for g in groups}
big = [g for g in groups if min(cnt[g]) >= 10]
FEATS = {'PaSST': 'passt_features_embed.pth', 'CLAP': 'clap_laion_audio.pth', 'MS-CLAP': 'clap_ms_audio.pth',
         'VGGish': 'vggish_features.pth'}   # VGGish split-half ceiling is unstable (<0.3): not reported
# method: (strong-side run, weak-side run); runs are embedding source names
METH = {'MMAudio (no control)': ('pa_mmaudio', 'pa_mmaudio'),
        'PAVAS (auto)': ('pa_pavas', 'pa_pavas'),
        'text strong/weak': ('pa_mm_text_strong', 'pa_mm_text_weak'),
        'gain x4 (whole clip)': ('gain_mm_s4', 'pa_mmaudio'),
        'DSP transient gain': ('dsp_gain_s4', 'pa_mmaudio'),
        'DSP gain + tilt': ('dsp_tilt_s4', 'pa_mmaudio'),
        'knob v10 x4': ('pa_pavaspp10_m4', 'pa_pavaspp10'),
        'knob v11 x4': ('pa_pavaspp11_m4', 'pa_pavaspp11')}
rng = np.random.default_rng(0)


def load(kind, src, fn):
    d = torch.load(f'{EMB}/{kind}/{src}/{fn}', map_location='cpu', weights_only=False)
    v = {k: np.asarray(x, dtype=np.float64) for k, x in d.items()}
    return {k: (x.mean(0) if x.ndim > 1 else x) for k, x in v.items()}   # VGGish: mean over 0.96 s frames


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


res = {}
for kind in ('raw', 'norm'):
    for fname, fn in FEATS.items():
        try:
            E = {s: load(kind, s, fn) for s in {'GT'} | {x for m in METH.values() for x in m}}
        except FileNotFoundError as ex:
            print('missing', ex); continue
        key = f'{kind}/{fname}'; res[key] = {}
        ids = lambda g, s: [r['id'] for r in meta if r['gid'] == g and r['strong'] == s]
        dgt = {g: np.mean([E['GT'][i] for i in ids(g, True)], 0) - np.mean([E['GT'][i] for i in ids(g, False)], 0) for g in groups}
        ceil = []
        for g in big:
            S, W = ids(g, True), ids(g, False); v = []
            for _ in range(20):
                ps, pw = rng.permutation(S), rng.permutation(W); hs, hw = len(S) // 2, len(W) // 2
                d1 = np.mean([E['GT'][i] for i in ps[:hs]], 0) - np.mean([E['GT'][i] for i in pw[:hw]], 0)
                d2 = np.mean([E['GT'][i] for i in ps[hs:]], 0) - np.mean([E['GT'][i] for i in pw[hw:]], 0)
                v.append(cos(d1, d2))
            ceil.append(np.mean(v))
        res[key]['GT split-half (ceiling)'] = {'composite': float(np.mean(ceil))}
        for m, (s, w) in METH.items():
            comp = [cos(np.mean([E[s][i] for i in ids(g, True)], 0) - np.mean([E[w][i] for i in ids(g, False)], 0), dgt[g]) for g in big]
            out = {'composite': float(np.mean(comp)), 'composite_per_group': dict(zip(big, map(float, comp)))}
            if s != w:
                ed = [cos(np.mean([E[s][i] - E[w][i] for i in ids(g, True) + ids(g, False)], 0), dgt[g]) for g in big]
                out['edit'] = float(np.mean(ed)); out['edit_pos'] = int(sum(x > 0 for x in ed)); out['edit_per_group'] = dict(zip(big, map(float, ed)))
            res[key][m] = out
        print(f'\n== {key}  ({len(big)} groups, mean cosine with the real strong-weak direction)')
        for m, o in res[key].items():
            e = f"  edit {o['edit']:+.3f} ({o['edit_pos']}/{len(big)} groups > 0)" if 'edit' in o else ''
            print(f'{m:26s} composite {o["composite"]:+.3f}{e}')
json.dump(res, open(f'{G}/emb_direction.json', 'w'), indent=1)

# paired per-group comparison of control edits (bootstrap over groups)
for key in res:
    if 'VGGish' in key: continue
    r = res[key]; line = []
    for a, b in [('knob v11 x4', 'DSP gain + tilt'), ('knob v11 x4', 'DSP transient gain'), ('knob v11 x4', 'text strong/weak')]:
        d = np.array([r[a]['edit_per_group'][g] - r[b]['edit_per_group'][g] for g in big])
        bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        line.append(f'{a[:8]}-{b[:12]} {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]')
    print(f'{key:14s} ' + ' | '.join(line))
json.dump(res, open(f'{G}/emb_direction.json', 'w'), indent=1)
