"""Per-hit loudness dynamics: does the model's loudness at each annotated hit follow the real recording's?"""
import json, sys, pickle
from pathlib import Path
import numpy as np, librosa
F = Path.home() / 'datasets/greatest_hits/feas'
hits = json.load(open(F / 'gh-test-hits.json')); ids = sorted(hits)
SR, HOP = 16000, 80
def rms_db(p):
    y, _ = librosa.load(str(p), sr=SR, duration=8.0)
    r = librosa.feature.rms(y=y, frame_length=512, hop_length=HOP)[0]
    return 20 * np.log10(r + 1e-6)
def per_hit(db, hs, lo=0.0, hi=0.2):
    t = np.arange(len(db)) * HOP / SR
    return np.array([db[(t >= h + lo) & (t < h + hi)].max(initial=-120) for h in hs])
def mel(p):
    y, _ = librosa.load(str(p), sr=SR, duration=8.0)
    return librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=160, n_mels=64))
rows = []
for c in ids:
    hs = [h for h in hits[c] if h < 7.8]
    if len(hs) < 6: continue
    g = per_hit(rms_db(F / 'gt_audio' / f'{c}.wav'), hs, -0.02, 0.1)
    if g.max() - g.min() < 6: continue        # real hits must vary in strength
    a = per_hit(rms_db(F / 'gen/gh_mmaudio' / f'{c}.flac'), hs)
    b = per_hit(rms_db(F / 'gen/gh_pavas' / f'{c}.flac'), hs)
    ra, rb = np.corrcoef(g, a)[0, 1], np.corrcoef(g, b)[0, 1]
    d = float(np.abs(mel(F / 'gen/gh_mmaudio' / f'{c}.flac') - mel(F / 'gen/gh_pavas' / f'{c}.flac')).mean())
    rows.append((c, len(hs), float(g.max() - g.min()), ra, rb, d))
R = np.array([[r[3], r[4], r[5]] for r in rows])
print('clips', len(rows), 'mean corr MMAudio', np.nanmean(R[:, 0]).round(3), 'PAVAS', np.nanmean(R[:, 1]).round(3),
      'PAVAS better in', int(np.nansum(R[:, 1] > R[:, 0])), 'clips; mean mel diff', R[:, 2].mean().round(2))
rng = np.random.default_rng(0); diff = R[:, 1] - R[:, 0]; diff = diff[~np.isnan(diff)]
bs = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
print('PAVAS-MMAudio corr diff', diff.mean().round(3), 'CI', np.percentile(bs, [2.5, 97.5]).round(3))
cand = sorted(rows, key=lambda r: -(r[4] - r[3]) * r[5])
for r in cand[:8]: print(r[0], 'n', r[1], 'gt range %.1f' % r[2], 'corr mm %.2f pv %.2f' % (r[3], r[4]), 'mel diff %.1f' % r[5])
json.dump(rows, open('dyn_rows.json', 'w'))
