"""Control matrix: what each inference-time knob changes in the generated audio, paired per clip with the
x1 output of the same model (same seeds).

For every run <base>_<tag> next to <base>:
  level  : RMS level change (dB)
  pitch  : change of the median spectral centroid over active frames, in semitones (12 log2 ratio)
  decay  : change of the ring-down, dB: per detected onset, mean frame level 0.1-0.4 s after the onset
           minus the onset frame level, averaged over onsets (negative = dies out faster / more damped)
Rows are knobs, columns are measured effects: the diagonal should follow the knob, the rest stay near 0.
  python tools/pavas_pp/knob_matrix.py --root <eval root> --base t_pavaspp7 [--every 1] [--out m.json]
"""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np

SR, HOP = 16000, 160


def feats(p):
    y, _ = librosa.load(p, sr=SR, duration=8.0)
    level = 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-8)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=HOP)) ** 2
    fdb = 10 * np.log10(S.sum(0) + 1e-10)
    act = fdb > fdb.max() - 40
    cen = librosa.feature.spectral_centroid(S=np.sqrt(S), sr=SR)[0]
    pitch = 12 * np.log2(np.median(cen[act]) + 1e-6) if act.any() else np.nan
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP, units='frames', wait=10)
    fps = SR / HOP
    d = [fdb[o + int(.1 * fps):o + int(.4 * fps)].mean() - fdb[o:o + 3].max() for o in on if o + int(.4 * fps) < len(fdb)]
    return level, pitch, (np.mean(d) if d else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    d = lambda n: Path(a.root) / n / n / 'test-sampled' / '000000000'
    ids = sorted(p.stem for p in d(a.base).glob('*.flac'))[::a.every]
    base = {i: feats(d(a.base) / f'{i}.flac') for i in ids}
    res = {}
    print(f'{a.base}: {len(ids)} clips    columns: level dB | pitch semitones | decay dB  (mean ± s.e., paired vs x1)')
    for run in sorted(p.name for p in Path(a.root).glob(f'{a.base}_*')):
        if not d(run).exists():
            continue
        rows = np.array([np.subtract(feats(d(run) / f'{i}.flac'), base[i]) for i in ids if (d(run) / f'{i}.flac').exists()])
        mu = np.nanmean(rows, 0); se = np.nanstd(rows, 0) / np.sqrt(np.sum(~np.isnan(rows), 0))
        res[run] = {'n': len(rows), 'level': [mu[0], se[0]], 'pitch_st': [mu[1], se[1]], 'decay_db': [mu[2], se[2]]}
        print(f'  {run[len(a.base) + 1:]:8s} level {mu[0]:+6.2f}±{se[0]:.2f} | pitch {mu[1]:+6.2f}±{se[1]:.2f} | '
              f'decay {mu[2]:+6.2f}±{se[2]:.2f}  [{len(rows)}]', flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2, default=float))


if __name__ == '__main__':
    main()
