# PAVAS++ v10 + v11 listening set (same clips as compare10): for selected VGGSound test clips, mux every version's audio onto the source video
# (raw levels, no normalisation, so loudness differences stay audible) and draw a stacked mel spectrogram.
#   python make_compare10.py OUT_DIR
import json, subprocess, sys
from pathlib import Path
import librosa, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/dev/shm/shangjung/code/tools/pavas_pp')
from knob_matrix import feats  # level dB, centroid semitones, decay dB

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
SR, DUR = 16000, 8.0
ROOTS = [Path('/dev/shm/shangjung/eval'), Path('/project/shangjung/runs/eval')]
VIDEO = lambda i: Path(f'/project/data/vggsound/video/{i}.mp4')
GT = lambda i: Path(f'/dev/shm/shangjung/gt/test/audio/{i}.wav')
B = 't_pavaspp10'
B11 = 't_pavaspp11'
# (button label, spectrogram label, run or callable, group)
VERS = [('原聲 GT', 'GT', GT, 'ref'),
        ('MMAudio', 'MMAudio', 't_mmaudio', 'ref'),
        ('PAVAS', 'PAVAS', 't_pavas', 'ref'),
        ('PAVAS · 速度 ×2', 'PAVAS v x2', 't_pavas_v2', 'ref'),
        ('PAVAS++', 'PAVAS++', B, 'pp'),
        ('衝量 ×¼', 'PAVAS++ J x0.25', B + '_m025', 'imp'),
        ('衝量 ×½', 'PAVAS++ J x0.5', B + '_m05', 'imp'),
        ('衝量 ×2', 'PAVAS++ J x2', B + '_m2', 'imp'),
        ('衝量 ×4', 'PAVAS++ J x4', B + '_m4', 'imp'),
        ('阻尼加強', 'PAVAS++ damping+', B + '_d80', 'mat'),
        ('v11 衝量 ×¼', 'v11 J x0.25', B11 + '_m025', 'v11'),
        ('v11 原設定', 'v11', B11 + '_g0', 'v11'),
        ('v11 衝量 ×4', 'v11 J x4', B11 + '_m4', 'v11')]
SPEC_ROWS = ['PAVAS++', 'PAVAS++ J x4', 'v11', 'v11 J x4']
CLASSES = ['basketball bounce', 'hammering nails', 'chopping wood', 'striking pool', 'forging swords',
           'door slamming', 'striking bowling', 'bowling impact', 'opening or closing car doors', 'bouncing on trampoline']


def gen(run):
    for r in ROOTS:
        d = r / run / run / 'test-sampled' / '000000000'
        if d.exists():
            return d
    raise FileNotFoundError(run)


def apath(v, i):
    if callable(v):
        return v(i)
    d = gen(v)
    return next((d / f'{i}{e}' for e in ('.flac', '.wav') if (d / f'{i}{e}').exists()), None)


def mel_onsets(p):
    y, _ = librosa.load(p, sr=SR, duration=DUR)
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=160, n_mels=80), ref=1.0)
    o = librosa.onset.onset_strength(S=S, sr=SR, hop_length=160)
    on = librosa.onset.onset_detect(onset_envelope=o, sr=SR, hop_length=160, units='time', wait=3, delta=0.07)
    return S, o, on


def pick():
    tsv = [l.rstrip('\n').split('\t') for l in open('/project/data/vggsound/subset_impact20/vgg-test.tsv')][1:]
    out = []
    for c in CLASSES:
        cand = []
        for i, lab in tsv:
            if lab != c or not VIDEO(i).exists() or any(apath(v, i) is None for _, _, v, _ in VERS):
                continue
            _, o, on = mel_onsets(GT(i))
            if 2 <= len(on) <= 12:
                cand.append((np.sort(o)[-3:].mean() / (np.median(o) + 1e-3), i))
        best = None
        for peak, i in sorted(cand, reverse=True)[:10]:          # clearest GT impacts, then strongest knob response
            f = {t: feats(apath(v, i)) for t, v in [('x1', B), ('v025', B + '_m025'), ('v4', B + '_m4'), ('d80', B + '_d80')]}
            _, _, on = mel_onsets(apath(B, i))
            if not 1 <= len(on) <= 16 or f['v4'][0] - f['v025'][0] < 10:   # knob must act on this clip
                continue
            score = (f['v4'][0] - f['v025'][0]) / 18 + max(0.0, f['x1'][2] - f['d80'][2]) / 9 + peak / max(p for p, _ in cand)
            if best is None or score > best[0]:
                best = (score, i)
        if best:
            out.append((best[1], c))
            print('picked', c, best, flush=True)
    return out


def mux(video, audio, out, gain_db=0.0):
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(video), '-i', str(audio), '-t', str(DUR), '-af', f'volume={gain_db:.2f}dB',
                    '-map', '0:v:0', '-map', '1:a:0', '-vf', 'scale=-2:240', '-c:v', 'libx264', '-crf', '30',
                    '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '96k', '-movflags', '+faststart',
                    str(out)], check=True)


manifest = []
man10 = json.load(open('/dev/shm/shangjung/compare10/manifest.json'))
for cid, label in [(c['id'], c['label']) for c in man10]:
    rows = [(n, s, apath(v, cid), g) for n, s, v, g in VERS]
    base = feats(apath(B, cid)); base11 = feats(apath(B11 + '_g0', cid))
    # v11 generates at a -12 dB reference: one playback gain for all v11 tracks of the clip (<= +12 dB, no clipping)
    pk = max(np.abs(librosa.load(p, sr=SR, duration=DUR)[0]).max() for _, _, p, g in rows if g == 'v11')
    g11 = min(12.0, -0.5 - 20 * np.log10(pk))
    vids, spec = [], {}
    for k, (name, sname, p, grp) in enumerate(rows):
        lv, pt, dc = feats(p)
        f = f'vgg_{cid}_{k}.mp4'
        mux(VIDEO(cid), p, OUT / f, g11 if grp == 'v11' else 0.0)
        b0 = base11 if grp == 'v11' else base
        vids.append({'name': name, 'file': f, 'group': grp, 'level': float(lv),
                     'd_level': float(lv - b0[0]), 'd_pitch': float(pt - b0[1]),
                     'd_decay': float(dc - b0[2]) if np.isfinite(dc) and np.isfinite(b0[2]) else None})
        if sname in SPEC_ROWS:
            spec[sname] = (p, lv)
    fig, axes = plt.subplots(len(SPEC_ROWS), 1, figsize=(12, 1.25 * len(SPEC_ROWS)), sharex=True)
    for sname, ax in zip(SPEC_ROWS, axes):
        p, lv = spec[sname]
        S, o, on = mel_onsets(p)
        ax.imshow(S, origin='lower', aspect='auto', cmap='magma', extent=[0, S.shape[1] * 160 / SR, 0, 80], vmin=-50, vmax=30)
        ax.set_yticks([]); ax.set_ylabel(sname, rotation=0, ha='right', va='center', fontsize=9)
        ax.text(DUR - 0.05, 70, f'{lv:.1f} dB' + (' (ref -12 dB)' if sname.startswith('v11') else ''), color='white', ha='right', va='top', fontsize=8)
        ax.set_xlim(0, DUR)
    axes[-1].set_xlabel('time (s)   (RMS level of each version at top right)')
    fig.tight_layout(); fig.savefig(OUT / f'vgg_{cid}.png', dpi=90); plt.close(fig)
    manifest.append({'set': 'vgg', 'id': cid, 'label': label, 'spec': f'vgg_{cid}.png', 'videos': vids, 'gain11': float(g11)})
    print(cid, label, [(v['name'], round(v['d_level'], 1)) for v in vids], flush=True)
(OUT / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
print('done')
