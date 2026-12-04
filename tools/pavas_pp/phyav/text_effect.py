"""Paired effect of the caption alone: same clip, MMAudio with the 'strong' vs 'weak' caption (and vs the plain
label). Mean per-clip change in peak / floor / contrast (dB) and impact centroid (semitones), by group factor."""
import csv, numpy as np, librosa
from pair_level import levels
E = '/tmp/shangjung/eval'
gen = lambda n, i: f'{E}/{n}/{n}/test-sampled/000000000/{i}.flac'
f = librosa.fft_frequencies(sr=16000, n_fft=1024)


def cen(p):
    y, _ = librosa.load(p, sr=16000); S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2
    e = 10 * np.log10(S.sum(0) + 1e-10); Sa = S[:, e > e.max() - 10].sum(1)
    return 12 * np.log2((f * Sa).sum() / Sa.sum())


out = {}
for r in list(csv.DictReader(open('pa-meta.tsv'), delimiter='\t'))[::2]:
    i = r['id']; s, w, n = gen('pa_mm_text_strong', i), gen('pa_mm_text_weak', i), gen('pa_mmaudio', i)
    ls, lw, ln = levels(s, 8), levels(w, 8), levels(n, 8)
    out.setdefault(r['factor'], []).append([ls[0] - lw[0], ls[2] - lw[2], (ls[0] - ls[2]) - (lw[0] - lw[2]),
                                            cen(s) - cen(w), ls[0] - ln[0], lw[0] - ln[0]])
for k, v in out.items():
    v = np.array(v)
    print(f'{k:8s} n={len(v)} strong-weak: peak {v[:,0].mean():+.1f} floor {v[:,1].mean():+.1f} contrast {v[:,2].mean():+.1f} '
          f'centroid {v[:,3].mean():+.1f} st | vs plain label: strong {v[:,4].mean():+.1f} weak {v[:,5].mean():+.1f} dB peak')
