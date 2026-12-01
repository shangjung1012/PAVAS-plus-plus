"""Greatest Hits onset metrics for generated audio vs. annotated hit times.

Onsets: SuperFlux-style spectral flux on a log-mel spectrogram (same front end as apcc.py), peak
picking with a short minimum separation. Each detected onset is matched one-to-one to an annotated
hit within ±TOL (greedy by distance).
  precision / recall / F1   (onset F1 at ±50 ms)
  false onset rate          unmatched detections / all detections   (and per second)
  duplicate-impact rate     annotated hits with >= 2 detections within ±2·TOL (one physical hit
                            rendered as several sounds)
The ground-truth audio of each clip is scored too, as a reference.

  python tools/pavas_pp/gh_onset_metrics.py --hits gh-test-hits.json --gt_dir <dir with <id>.wav|flac> \
      --pred_dir <model A dir> [--pred_dir ...] [--out gh_metrics.json]
"""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np

SR, HOP, NFFT, NMELS, DUR = 16000, 80, 1024, 128, 8.0   # 5 ms hop for onset timing


def detect(path, wait_s, delta):
    y, _ = librosa.load(path, sr=SR, mono=True, duration=DUR)
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=NFFT, hop_length=HOP, n_mels=NMELS,
                                                           fmin=27.5, fmax=SR / 2))
    odf = librosa.onset.onset_strength(S=S, sr=SR, hop_length=HOP, lag=2, max_size=3)
    on = librosa.onset.onset_detect(onset_envelope=odf, sr=SR, hop_length=HOP, units='time', backtrack=False,
                                    wait=max(1, int(wait_s * SR / HOP)), delta=delta)
    return np.asarray(on)


def match(det, ref, tol):
    pairs = sorted((abs(d - r), i, j) for i, d in enumerate(det) for j, r in enumerate(ref) if abs(d - r) <= tol)
    ud, ur, m = set(), set(), 0
    for _, i, j in pairs:
        if i not in ud and j not in ur:
            ud.add(i); ur.add(j); m += 1
    return m


def score(dirpath, hits, tol, wait_s, delta):
    d = Path(dirpath)
    tp = nd = nr = dup = n = 0
    for cid, ref in hits.items():
        p = next((d / f'{cid}{e}' for e in ('.flac', '.wav') if (d / f'{cid}{e}').exists()), None)
        if p is None:
            continue
        det = detect(str(p), wait_s, delta)
        ref = np.asarray(ref)
        tp += match(det, ref, tol); nd += len(det); nr += len(ref); n += 1
        dup += sum(1 for r in ref if np.sum(np.abs(det - r) <= 2 * tol) >= 2)
    P = tp / max(nd, 1); R = tp / max(nr, 1)
    return {'clips': n, 'hits': nr, 'detections': nd, 'precision': P, 'recall': R,
            'f1': 2 * P * R / max(P + R, 1e-9), 'false_onset_rate': 1 - P,
            'false_onsets_per_s': (nd - tp) / max(n * DUR, 1e-9), 'duplicate_impact_rate': dup / max(nr, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hits', required=True)
    ap.add_argument('--gt_dir', required=True)
    ap.add_argument('--pred_dir', action='append', default=[])
    ap.add_argument('--tol', type=float, default=0.05)
    ap.add_argument('--wait_s', type=float, default=0.03)
    ap.add_argument('--delta', type=float, default=0.07)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    hits = json.load(open(a.hits))
    res = {'settings': vars(a), 'gt': score(a.gt_dir, hits, a.tol, a.wait_s, a.delta), 'models': {}}
    fmt = lambda r: (f"{r['clips']} clips  F1 {r['f1']:.3f} (P {r['precision']:.3f} R {r['recall']:.3f})  "
                     f"false-onset {r['false_onset_rate']:.3f} ({r['false_onsets_per_s']:.2f}/s)  dup {r['duplicate_impact_rate']:.3f}")
    print('GT   ', fmt(res['gt']))
    for d in a.pred_dir:
        res['models'][d] = score(d, hits, a.tol, a.wait_s, a.delta)
        print(Path(d).parent.name if Path(d).name == 'test-sampled' else d, fmt(res['models'][d]))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2) + '\n')


if __name__ == '__main__':
    main()
