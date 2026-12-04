"""Signal-processing baseline for the physical knobs: MMAudio output, the user-marked stronger side edited in the
STFT domain with the same physics the v12 knob is meant to learn (no generation).
  transient mask w(t) = clip((e(t) - median e) / 6 dB, 0, 1)   (e = frame level, as in the v11 gain cache)
  gain   : +G dB on impact frames only (w * G)
  tilt   : |X(f,t)| *= (f / 1 kHz) ** (w * a): a > 0 brighter (velocity), a < 0 darker (mass, size); a is fixed per
           direction, calibrated so the mean impact-centroid shift over 60 clips matches Hertz contact scaling for a
           x4 knob (velocity +4.8 semitones, mass / size -9.6).
Writes dsp_gain_s4 (gain only, transient), dsp_tilt_s4 (gain + tilt) as float wav.
  python dsp_baseline.py      (gpu5)
"""
import csv, os
import numpy as np, librosa, soundfile as sf
G, E = '/tmp/shangjung/phyav', '/tmp/shangjung/eval'
src = f'{E}/pa_mmaudio/pa_mmaudio/test-sampled/000000000'
strong_a = {'m01_c03_t08_s02_g008'}
SR, NF, HOP, GAIN = 16000, 1024, 256, 12.0
TARGET = {'velocity': 4.8, 'mass': -9.6, 'size': -9.6}
f = librosa.fft_frequencies(sr=SR, n_fft=NF); ff = np.maximum(f, 50.0) / 1000.0


def edit(y, gain, a):
    X = librosa.stft(y, n_fft=NF, hop_length=HOP)
    e = 10 * np.log10((np.abs(X) ** 2).sum(0) + 1e-10)
    w = np.clip((e - np.median(e)) / 6.0, 0, 1)
    X = X * 10 ** (w * gain / 20) * ff[:, None] ** (w * a)
    return librosa.istft(X, hop_length=HOP, length=len(y))


def centroid(y):
    S = np.abs(librosa.stft(y, n_fft=NF, hop_length=HOP)) ** 2
    e = 10 * np.log10(S.sum(0) + 1e-10); Sa = S[:, e > e.max() - 10].sum(1)
    return 12 * np.log2((f * Sa).sum() / Sa.sum() + 1e-6)


meta = list(csv.DictReader(open(f'{G}/pa-meta.tsv'), delimiter='\t'))
load = lambda i: sf.read(f'{src}/{i}.flac', dtype='float32')[0]
cal = [load(r['id']) for r in meta[::len(meta) // 60][:60]]
alpha = {}
for t in sorted(set(TARGET.values())):
    lo, hi = (0.0, 3.0) if t > 0 else (-3.0, 0.0)
    for _ in range(20):
        mid = (lo + hi) / 2
        s = np.mean([centroid(edit(y, GAIN, mid)) - centroid(y) for y in cal])
        lo, hi = (mid, hi) if s < t else (lo, mid)
    alpha[t] = (lo + hi) / 2
    print(f'target {t:+.1f} st -> a = {alpha[t]:+.3f}', flush=True)
for name, tilt in [('dsp_gain_s4', False), ('dsp_tilt_s4', True)]:
    d = f'{G}/{name}'; os.makedirs(d, exist_ok=True)
    for r in meta:
        y = load(r['id'])
        if (r['side'] == 'a') == (r['gid'] in strong_a):
            y = edit(y, GAIN, alpha[TARGET[r['factor']]] if tilt else 0.0)
        sf.write(f"{d}/{r['id']}.wav", y, SR, subtype='FLOAT')
    print(name, len(os.listdir(d)), flush=True)
