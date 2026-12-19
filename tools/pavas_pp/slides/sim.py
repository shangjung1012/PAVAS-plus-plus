import json, sys
from pathlib import Path
import numpy as np, librosa
sys.path.insert(0, str(Path.home() / 'Documents/PAVAS-plus-plus/tools/pavas_pp'))
import gh_onset_metrics as om
F = Path.home() / 'datasets/greatest_hits/feas'
ids = sorted(json.load(open(F / 'gh-test-hits.json')))[:120]
def mel(p):
    y, _ = librosa.load(str(p), sr=16000, duration=8.0)
    return librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=16000, n_fft=1024, hop_length=160, n_mels=64))
def env(p):
    y, _ = librosa.load(str(p), sr=16000, duration=8.0); return librosa.onset.onset_strength(y=y, sr=16000, hop_length=160)
def corr(a, b):
    n = min(len(a), len(b)); return np.corrcoef(a[:n], b[:n])[0, 1]
r = {'mm-pv': [], 'mm-gt': [], 'pv-gt': [], 'mm-ft': []}
m = {'mm-pv': [], 'mm-gt': []}
for c in ids:
    a, b, g, f = F/'gen/gh_mmaudio'/f'{c}.flac', F/'gen/gh_pavas'/f'{c}.flac', F/'gt_audio'/f'{c}.wav', F/'gen7/gh_b1cap'/f'{c}.flac'
    ea, eb, eg, ef = env(a), env(b), env(g), env(f)
    r['mm-pv'].append(corr(ea, eb)); r['mm-gt'].append(corr(ea, eg)); r['pv-gt'].append(corr(eb, eg)); r['mm-ft'].append(corr(ea, ef))
    ma, mb, mg = mel(a), mel(b), mel(g)
    m['mm-pv'].append(np.abs(ma - mb).mean()); m['mm-gt'].append(np.abs(ma - mg).mean())
for k, v in r.items(): print('onset-envelope corr', k, round(float(np.nanmean(v)), 3))
for k, v in m.items(): print('mean |Δlog-mel| dB', k, round(float(np.mean(v)), 2))
