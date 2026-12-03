# Controllability: paired per-clip change of generated audio vs. a reference run (same seeds).
#   log-mel L1 distance to reference, loudness (RMS dB), top-3 onset strength.
import sys, numpy as np, librosa
from pathlib import Path
import os
E = Path(os.environ.get('EVAL_ROOT', '/project/shangjung/runs/eval')); SR = 16000
ref, runs = sys.argv[1], sys.argv[2:]
d = lambda n: E / n / n / 'test-sampled' / '000000000'
ids = sorted(p.stem for p in d(ref).glob('*.flac'))[::4]   # every 4th clip (~245)
def feat(p):
    y, _ = librosa.load(p, sr=SR, duration=8.0)
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=160, n_mels=80), ref=1.0)
    o = librosa.onset.onset_strength(S=S, sr=SR, hop_length=160)
    return S, 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-8), np.sort(o)[-3:].mean()
R = {i: feat(d(ref) / f'{i}.flac') for i in ids}
print(f'reference {ref}: {len(ids)} clips, loud {np.mean([r[1] for r in R.values()]):.2f} dB, onset {np.mean([r[2] for r in R.values()]):.3f}')
for n in runs:
    D, L, O = [], [], []
    for i in ids:
        p = d(n) / f'{i}.flac'
        if not p.exists(): continue
        S, l, o = feat(p); S0, l0, o0 = R[i]; T = min(S.shape[1], S0.shape[1])
        D.append(np.abs(S[:, :T] - S0[:, :T]).mean()); L.append(l - l0); O.append(o - o0)
    D, L, O = map(np.array, (D, L, O))
    print(f'{n:20s} melL1 {D.mean():6.2f} dB | Δloud {L.mean():+.2f} ± {L.std()/np.sqrt(len(L)):.2f} dB | Δonset {O.mean():+.3f} ± {O.std()/np.sqrt(len(O)):.3f}')
