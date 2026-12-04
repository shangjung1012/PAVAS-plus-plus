"""Impulse-knob effect per clip, paired with the same model's x1 output (same seeds): change of
  peak     : max 50 ms frame level (dB)  -- impact loudness
  rms      : clip RMS level (dB)
  floor    : 10th percentile of the 50 ms frame levels (dB)  -- background between impacts
  contrast : peak - floor                                     -- how much the impact stands out
  python knob_peak.py --root <eval root> --ref <x1 run> --run <knob run> [--run ...] [--every 1]
"""
import argparse
from pathlib import Path

import librosa
import numpy as np

SR, FR = 16000, 800


def lv(p):
    y, _ = librosa.load(p, sr=SR, duration=8.0)
    f = 10 * np.log10((librosa.util.frame(y, frame_length=FR, hop_length=FR // 2) ** 2).mean(0) + 1e-10)
    return np.array([f.max(), 10 * np.log10((y ** 2).mean() + 1e-10), np.percentile(f, 10)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--run', action='append', required=True)
    ap.add_argument('--every', type=int, default=1)
    a = ap.parse_args()
    d = lambda n: Path(a.root) / n / n / 'test-sampled' / '000000000'
    ids = sorted(p.stem for p in d(a.ref).glob('*.flac'))[::a.every]
    ref = {i: lv(d(a.ref) / f'{i}.flac') for i in ids}
    print(f'ref {a.ref}: {len(ids)} clips; mean +- s.e. of the paired change (dB)')
    for r in a.run:
        x = np.array([lv(d(r) / f'{i}.flac') - ref[i] for i in ids if (d(r) / f'{i}.flac').exists()])
        x = np.c_[x, x[:, 0] - x[:, 2]]
        print(f'  {r:24s} n={len(x):4d}  ' + '  '.join(f'{k} {m:+6.2f}+-{s:.2f}' for k, m, s in
              zip(('peak', 'rms', 'floor', 'contrast'), x.mean(0), x.std(0) / np.sqrt(len(x)))), flush=True)


if __name__ == '__main__':
    main()
