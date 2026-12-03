"""Controllability curve: loudness of generated audio vs. the inference-time velocity scale.

For a model evaluated at velocity scales s (runs <prefix>_v8, _v4, _v2, _v05, _v025, _v0125 next to the x1 run
<prefix>), per clip and paired with the x1 output (same seeds):
  dL(s) = RMS level (dB) - RMS level at x1
The fitted slope (dB per doubling of the velocity) and R^2 come from least squares over log2 s.
Physics reference: impact sound pressure ~ impact speed  ->  +6.02 dB per doubling.
  python tools/pavas_pp/control_curve.py --root <eval root> --model t_pavaspp5 --model t_pavas5 [--every 2]
"""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np

SCALES = {'v0125': 0.125, 'v025': 0.25, 'v05': 0.5, 'v2': 2.0, 'v4': 4.0, 'v8': 8.0}


def rms_db(p):
    y, _ = librosa.load(p, sr=16000, duration=8.0)
    return 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--model', action='append', required=True)
    ap.add_argument('--every', type=int, default=2, help='use every n-th clip')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    R = Path(a.root)
    d = lambda n: R / n / n / 'test-sampled' / '000000000'
    res = {}
    for m in a.model:
        ids = sorted(p.stem for p in d(m).glob('*.flac'))[::a.every]
        base = {i: rms_db(d(m) / f'{i}.flac') for i in ids}
        xs, ys, rows = [], [], {}
        for tag, s in SCALES.items():
            run = f'{m}_{tag}'
            if not d(run).exists():
                continue
            dl = np.array([rms_db(d(run) / f'{i}.flac') - base[i] for i in ids if (d(run) / f'{i}.flac').exists()])
            rows[s] = (float(dl.mean()), float(dl.std() / np.sqrt(len(dl))), len(dl))
            xs += [np.log2(s)] * len(dl); ys += dl.tolist()
        xs, ys = np.array(xs + [0.0] * len(ids)), np.array(ys + [0.0] * len(ids))
        slope = float(np.polyfit(xs, ys, 1)[0]) if len(set(xs)) > 1 else float('nan')
        pred = slope * xs
        r2 = 1 - float(((ys - pred) ** 2).sum() / ((ys - ys.mean()) ** 2).sum()) if len(ys) > 1 else float('nan')
        res[m] = {'base_level_db': float(np.mean(list(base.values()))), 'clips': len(ids), 'dl': rows,
                  'slope_db_per_doubling': slope, 'r2': r2}
        line = '  '.join(f'x{s:g}: {v[0]:+6.2f}±{v[1]:.2f}' for s, v in sorted(rows.items()))
        print(f'{m:14s} level@x1 {res[m]["base_level_db"]:6.2f} dB | {line} | slope {slope:+.2f} dB/doubling '
              f'(physics 6.02), R² {r2:.2f}')
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
