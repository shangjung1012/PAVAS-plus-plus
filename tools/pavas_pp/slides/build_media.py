"""Build 4-s listening clips + onset-strip data for the open-slide deck.
  python build_media.py spec.json <slide assets/media dir>
spec: [{"id": g, "clip": cid, "t0": optional, "shift": optional seconds, "items": [{"key": k, "src": "gt" | run dir}]}]
Outputs <g>_<k>.mp4, <g>.jpg and clips.json ({g: {t0, dur, hits, shifted, items: {k: {env, det}}}})."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
import librosa, soundfile as sf
sys.path.insert(0, str(Path.home() / 'Documents/PAVAS-plus-plus/tools/pavas_pp'))
import gh_onset_metrics as om   # noqa: E402

F = Path.home() / 'datasets/greatest_hits/feas'
VID = Path.home() / 'datasets/greatest_hits/gh_pp_video'
DUR, FPS_ENV = 4.0, 50
spec = json.load(open(sys.argv[1])); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
ev = json.load(open(F / 'gh-test-events.json'))
hits_all = {c: [e[0] for e in r['events']] for c, r in ev.items()}
data = {}


def src_path(src, cid):
    if src == 'gt':
        return F / 'gt_audio' / f'{cid}.wav'
    d = Path(src).expanduser()
    return next(d / f'{cid}{e}' for e in ('.flac', '.wav') if (d / f'{cid}{e}').exists())


def envelope(path):
    y, _ = librosa.load(str(path), sr=om.SR, mono=True, duration=om.DUR)
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=om.SR, n_fft=om.NFFT, hop_length=om.HOP,
                                                           n_mels=om.NMELS, fmin=27.5, fmax=om.SR / 2))
    odf = librosa.onset.onset_strength(S=S, sr=om.SR, hop_length=om.HOP, lag=2, max_size=3)
    t = np.arange(len(odf)) * om.HOP / om.SR
    return t, odf


for g in spec:
    cid, shift = g['clip'], g.get('shift', 0.0)
    hits = np.asarray(hits_all[cid]); sh = hits + shift
    ref = sh if shift else hits
    if 't0' in g:
        t0 = g['t0']
    else:   # 4-s window with the most (reference) hits, hits away from the edges
        grid = np.arange(0, 8.0 - DUR + 1e-6, 0.25)
        t0 = float(grid[np.argmax([np.sum((ref >= s + 0.15) & (ref <= s + DUR - 0.15)) for s in grid])])
    win = lambda a: [round(float(x - t0), 3) for x in a if t0 <= x < t0 + DUR]
    rec = {'clip': cid, 't0': t0, 'dur': DUR, 'hits': win(hits), 'shifted': win(sh) if shift else None, 'items': {},
           'meta': g.get('meta', {})}
    base = OUT / f'.{g["id"]}_v.mp4'
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-ss', f'{t0:.3f}', '-i', str(VID / f'{cid}.mp4'),
                    '-t', f'{DUR}', '-an', '-vf', 'scale=912:512:flags=lanczos', '-c:v', 'libx264', '-crf', '24',
                    '-preset', 'slow', '-pix_fmt', 'yuv420p', str(base)], check=True)
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-ss', '0.5', '-i', str(base), '-frames:v', '1',
                    '-q:v', '4', str(OUT / f'{g["id"]}.jpg')], check=True)
    for it in g['items']:
        p = src_path(it['src'], cid)
        w, sr = sf.read(str(p), dtype='float32', always_2d=True); w = w.mean(1)
        seg = w[int(t0 * sr): int((t0 + DUR) * sr)]
        pk = float(np.abs(w).max()); gain = 0.7 / pk if pk > 1e-4 else 1.0
        wav = OUT / f'.{g["id"]}_{it["key"]}.wav'
        sf.write(str(wav), seg * gain, sr)
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', str(base), '-i', str(wav), '-map', '0:v',
                        '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '128k', '-ac', '1', '-shortest',
                        '-movflags', '+faststart', str(OUT / f'{g["id"]}_{it["key"]}.mp4')], check=True)
        wav.unlink()
        t, odf = envelope(p)
        m = (t >= t0) & (t < t0 + DUR); tt, oo = t[m] - t0, odf[m]
        grid = np.arange(0, DUR, 1 / FPS_ENV)
        env = np.array([oo[(tt >= a) & (tt < a + 1 / FPS_ENV)].max(initial=0) for a in grid])
        env = env / max(np.percentile(odf, 99.5), 1e-6)
        det = om.detect(str(p), 0.03, 0.07)
        rec['items'][it['key']] = {'env': [round(float(min(x, 1.0)), 3) for x in env], 'det': win(det)}
    base.unlink()
    data[g['id']] = rec
    print(g['id'], cid, 't0', t0, 'hits', len(rec['hits']), flush=True)
json.dump(data, open(OUT / 'clips.json', 'w'))
