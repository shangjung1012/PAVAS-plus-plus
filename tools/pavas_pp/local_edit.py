"""Local (time-windowed) velocity edits: the velocity is scaled only for t >= 4 s (vel_from=0.5).

Per clip, paired with the x1 output of the same model (same seeds), the RMS level change is measured
separately in the edited half (4-8 s; physics: 20 log10 s) and in the untouched half (0-4 s, minus a
0.25 s guard band before the edit; ideal 0 dB = no leakage). Selectivity = edited-half change minus
untouched-half change.
  python tools/pavas_pp/local_edit.py --root <eval root> --model t_pavaspp5 --model t_pavas5 [--tags h4 h025]
"""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np

SR, CUT, GUARD = 16000, 4.0, 0.25
SCALE = {'h4': 4.0, 'h025': 0.25}


def halves(p):
    y, _ = librosa.load(p, sr=SR, duration=8.0)
    db = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-8)
    return db(y[:int((CUT - GUARD) * SR)]), db(y[int(CUT * SR):])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--model', action='append', required=True)
    ap.add_argument('--tags', nargs='+', default=['h4', 'h025'])
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    d = lambda n: Path(a.root) / n / n / 'test-sampled' / '000000000'
    rng = np.random.default_rng(0)
    res = {}
    for tag in a.tags:
        runs = [m for m in a.model if d(f'{m}_{tag}').exists()]
        ids = sorted(set.intersection(*[{p.stem for p in d(f'{m}_{tag}').glob('*.flac')} for m in runs])
                     & set.intersection(*[{p.stem for p in d(m).glob('*.flac')} for m in runs]))
        phys = 20 * np.log10(SCALE[tag])
        sel = {}
        for m in runs:
            b = np.array([halves(d(m) / f'{i}.flac') for i in ids])
            e = np.array([halves(d(f'{m}_{tag}') / f'{i}.flac') for i in ids])
            dd = e - b                                   # (N, 2): [untouched, edited]
            sel[m] = dd[:, 1] - dd[:, 0]
            res[f'{m}_{tag}'] = {'clips': len(ids), 'untouched_db': float(dd[:, 0].mean()),
                                 'edited_db': float(dd[:, 1].mean()), 'selectivity_db': float(sel[m].mean()),
                                 'abs_leak_db': float(np.abs(dd[:, 0]).mean())}
            r = res[f'{m}_{tag}']
            print(f'{m:11s} {tag}: edited half {r["edited_db"]:+6.2f} dB (physics {phys:+.2f}) | untouched half '
                  f'{r["untouched_db"]:+6.2f} dB (mean |leak| {r["abs_leak_db"]:.2f}) | selectivity {r["selectivity_db"]:+6.2f}  [{len(ids)} clips]')
        if len(runs) == 2:
            z = sel[runs[0]] - sel[runs[1]]
            bs = [z[rng.integers(0, len(z), len(z))].mean() for _ in range(5000)]
            print(f'  {runs[0]} - {runs[1]} selectivity: {z.mean():+.2f} dB [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]')
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
