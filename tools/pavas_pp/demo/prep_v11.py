# Write the v11 knob track for each showcase pair (stronger side impulse x4, weaker side x1) as float WAV with
# one playback gain per group (<= +12 dB, the training reference offset, lowered if needed to avoid clipping),
# and add its version entry (pair delta from the raw audio, group mean from pair_level_v11.json) to picks.json.
import json
from pathlib import Path
import librosa, numpy as np, soundfile as sf
D = Path(__file__).parent
SRC = lambda run, i: D / 'v11_pairs' / run / run / 'test-sampled' / '000000000' / f'{i}.flac'
picks = json.load(open(D / 'demo_pairs' / 'picks.json'))
res = json.load(open(D / 'pair_level_v11.json'))
def peak(y, dur):
    y = y[:int(min(8, dur) * 16000)]
    f = 10 * np.log10((librosa.util.frame(np.pad(y, (0, max(0, 800 - len(y)))), frame_length=800, hop_length=400) ** 2).mean(0) + 1e-10)
    return float(f.max())
for p in picks:
    strong = 'a' if p['gid'].endswith('g008') else 'b'
    ys = {s: librosa.load(SRC('pa_pavaspp11_m4' if s == strong else 'pa_pavaspp11', p[s]), sr=16000)[0] for s in 'ab'}
    mx = max(np.abs(y).max() for y in ys.values())
    g_db = min(12.0, -0.5 - 20 * np.log10(mx))
    for s, y in ys.items():
        sf.write(D / 'demo_pairs' / f'knob11__{p[s]}.wav', (y * 10 ** (g_db / 20)).astype(np.float32), 16000, subtype='FLOAT')
    p['peak']['knob11'] = [peak(ys['a'], p['dur_a']), peak(ys['b'], p['dur_b'])]
    p['group']['knob11'] = res['PP11_knob']['groups'][p['gid']]['peak']
    p['gain11'] = float(g_db)
    print(p['gid'][-4:], f'gain {g_db:+.1f} dB  pair {p["peak"]["knob11"][1]-p["peak"]["knob11"][0]:+.1f}  group {p["group"]["knob11"]:+.1f}')
json.dump(picks, open(D / 'demo_pairs' / 'picks.json', 'w'), indent=1)
