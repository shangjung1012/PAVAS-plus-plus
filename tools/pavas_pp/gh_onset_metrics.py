"""Greatest Hits onset metrics for generated audio vs. annotated hit times.

Onsets: SuperFlux-style spectral flux on a log-mel spectrogram (same front end as apcc.py), peak
picking with a short minimum separation. Each detected onset is matched one-to-one to an annotated
hit within ±TOL (greedy by distance).
  precision / recall / F1   (onset F1 at ±50 ms)
  false onset rate          unmatched detections / all detections   (and per second)
  duplicate-impact rate     annotated hits with >= 2 detections within ±2·TOL (one physical hit
                            rendered as several sounds)
The ground-truth audio of each clip is scored too, as a reference. Each set also gets a chance baseline
(detections scored against another clip's hits), F1 at wider tolerances, and the constant time shift
that maximises F1 (a systematic audio lag shows up there).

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


def detect_dir(dirpath, ids, wait_s, delta):
    d = Path(dirpath); out = {}
    for cid in ids:
        p = next((d / f'{cid}{e}' for e in ('.flac', '.wav') if (d / f'{cid}{e}').exists()), None)
        if p is not None:
            out[cid] = detect(str(p), wait_s, delta)
    return out


def score(dets, hits, tol, shift=0.0, perm=None):
    """dets: {clip: onset times}; shift is subtracted from detections; perm maps clip -> clip whose hits
    are used (clip-shuffled chance baseline)."""
    tp = nd = nr = dup = n = 0
    for cid, det in dets.items():
        det = det - shift
        ref = np.asarray(hits[perm[cid] if perm else cid])
        tp += match(det, ref, tol); nd += len(det); nr += len(ref); n += 1
        dup += sum(1 for r in ref if np.sum(np.abs(det - r) <= 2 * tol) >= 2)
    P = tp / max(nd, 1); R = tp / max(nr, 1)
    return {'clips': n, 'hits': nr, 'detections': nd, 'precision': P, 'recall': R,
            'f1': 2 * P * R / max(P + R, 1e-9), 'false_onset_rate': 1 - P,
            'false_onsets_per_s': (nd - tp) / max(n * DUR, 1e-9), 'duplicate_impact_rate': dup / max(nr, 1)}


def best_shift(dets, hits, tol, grid=np.arange(-0.2, 0.2001, 0.01)):
    f = [score(dets, hits, tol, s)['f1'] for s in grid]
    return float(grid[int(np.argmax(f))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hits', required=True)
    ap.add_argument('--gt_dir', required=True)
    ap.add_argument('--pred_dir', action='append', default=[])
    ap.add_argument('--tol', type=float, default=0.05)
    ap.add_argument('--wait_s', type=float, default=0.03)
    ap.add_argument('--delta', type=float, default=0.07)
    ap.add_argument('--out', default=None)
    ap.add_argument('--tols', type=float, nargs='*', default=[0.1], help='extra tolerances to report F1 at')
    a = ap.parse_args()
    hits = json.load(open(a.hits)); ids = sorted(hits)
    rng = np.random.default_rng(0); sh = list(ids)
    while any(x == y for x, y in zip(ids, sh)):
        rng.shuffle(sh)
    perm = dict(zip(ids, sh))   # derangement: every clip scored against another clip's hits
    fmt = lambda r: (f"F1 {r['f1']:.3f} (P {r['precision']:.3f} R {r['recall']:.3f})  "
                     f"false-onset {r['false_onset_rate']:.3f} ({r['false_onsets_per_s']:.2f}/s)  dup {r['duplicate_impact_rate']:.3f}")
    res = {'settings': vars(a), 'models': {}}
    for name, d in [('GT', a.gt_dir)] + [(Path(d).parts[-3] if Path(d).name.isdigit() else d, d) for d in a.pred_dir]:
        dets = detect_dir(d, ids, a.wait_s, a.delta)
        r = {'main': score(dets, hits, a.tol), 'chance': score(dets, hits, a.tol, perm=perm),
             'f1_at': {str(t): score(dets, hits, t)['f1'] for t in a.tols}}
        r['best_shift_s'] = best_shift(dets, hits, a.tol)
        r['f1_best_shift'] = score(dets, hits, a.tol, r['best_shift_s'])['f1']
        res['models'][name] = r
        print(f"{name:20s} {r['main']['clips']} clips  {fmt(r['main'])}")
        print(f"{'':20s} chance F1 {r['chance']['f1']:.3f}  " + '  '.join(f'F1@{t}s {v:.3f}' for t, v in r['f1_at'].items())
              + f"  best shift {r['best_shift_s']*1000:+.0f} ms -> F1 {r['f1_best_shift']:.3f}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2, default=float) + '\n')


if __name__ == '__main__':
    main()
