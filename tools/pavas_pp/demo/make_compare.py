# Build a qualitative comparison set: for selected clips, mux each model's generated audio onto the
# source video (small mp4) and draw stacked mel spectrograms with onsets / annotated hits.
#   python make_compare.py OUT_DIR
import json, subprocess, sys
from pathlib import Path
import librosa, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
E = Path('/project/shangjung/runs/eval'); SR = 16000; DUR = 8.0
G = Path('/project/data/greatest_hits/pavaspp')
LOCAL = Path('/dev/shm/shangjung/eval')
gen = lambda n: (LOCAL if (LOCAL / n).exists() else E) / n / n / 'test-sampled' / '000000000'
SETS = {
    'vgg': dict(video=lambda i: Path(f'/project/data/vggsound/video/{i}.mp4'),
                versions=[('GT', lambda i: Path(f'/dev/shm/shangjung/gt/test/audio/{i}.wav')),
                          ('MMAudio', 't_mmaudio'), ('PAVAS v1', 't_pavas'), ('PAVAS v5', 't_pavas5'),
                          ('PAVAS++ v5', 't_pavaspp5'), ('PAVAS++ v5 · v×0.25', 't_pavaspp5_v025'),
                          ('PAVAS++ v5 · v×4', 't_pavaspp5_v4')]),
    'gh': dict(video=lambda i: G / 'video' / f'{i}.mp4',
               versions=[('GT', lambda i: G / 'gt_audio' / f'{i}.wav'),
                         ('MMAudio', 'gh_mmaudio'), ('PAVAS v1', 'gh_pavas'), ('PAVAS v5', 'gh_pavas5'),
                         ('PAVAS++ v5', 'gh_pavaspp5'), ('PAVAS++ v5 · v×0.25', 'gh_pavaspp5_v025'),
                         ('PAVAS++ v5 · v×4', 'gh_pavaspp5_v4')]),
}


def apath(v, i):
    if callable(v):
        return v(i)
    return next((gen(v) / f'{i}{e}' for e in ('.flac', '.wav') if (gen(v) / f'{i}{e}').exists()), None)


def mel_onsets(p):
    y, _ = librosa.load(p, sr=SR, duration=DUR)
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=160, n_mels=80), ref=1.0)
    o = librosa.onset.onset_strength(S=S, sr=SR, hop_length=160)
    on = librosa.onset.onset_detect(onset_envelope=o, sr=SR, hop_length=160, units='time', wait=3, delta=0.07)
    return S, o, on


def pick_vgg():
    tsv = [l.rstrip('\n').split('\t') for l in open('/project/data/vggsound/subset_impact20/vgg-test.tsv')][1:]
    want = ['basketball bounce', 'hammering nails', 'chopping wood', 'striking pool', 'forging swords', 'door slamming']
    out = []
    for c in want:
        best = None
        for i, lab in tsv:
            if lab != c or not SETS['vgg']['video'](i).exists() or apath('t_pavaspp', i) is None:
                continue
            _, o, on = mel_onsets(SETS['vgg']['versions'][0][1](i))
            peak = np.sort(o)[-3:].mean() / (np.median(o) + 1e-3)   # clear, separated impacts
            if 2 <= len(on) <= 12 and (best is None or peak > best[0]):
                best = (peak, i)
        if best:
            out.append((best[1], c))
    return out


def pick_gh(hits):
    cand = sorted((len(h), i) for i, h in hits.items() if 6 <= len(h) <= 16)
    step = max(1, len(cand) // 4)
    return [(i, f'Greatest Hits, {n} annotated hits') for n, i in cand[::step][:4]]


def mux(video, audio, out):
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(video), '-i', str(audio), '-t', str(DUR),
                    '-map', '0:v:0', '-map', '1:a:0', '-vf', 'scale=-2:240', '-c:v', 'libx264', '-crf', '30',
                    '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '96k', '-movflags', '+faststart',
                    str(out)], check=True)


hits = json.load(open(G / 'gh-test-hits.json'))
manifest = []
for set_name, clips in [('vgg', pick_vgg()), ('gh', pick_gh(hits))]:
    S_ = SETS[set_name]
    for cid, label in clips:
        rows = [(name, apath(v, cid)) for name, v in S_['versions']]
        rows = [(n, p) for n, p in rows if p is not None and Path(p).exists()]
        ann = hits.get(cid, []) if set_name == 'gh' else []
        fig, axes = plt.subplots(len(rows), 1, figsize=(12, 1.25 * len(rows)), sharex=True)
        vids = []
        for k, ((name, p), ax) in enumerate(zip(rows, axes)):
            S, o, on = mel_onsets(p)
            ax.imshow(S, origin='lower', aspect='auto', cmap='magma', extent=[0, S.shape[1] * 160 / SR, 0, 80], vmin=-50, vmax=30)
            for t in ann:
                ax.axvline(t, color='#5ad1ff', lw=1.0, ls='--', alpha=0.9)
            ax.plot(on, np.full(len(on), 74), 'v', color='white', ms=5)
            ax.set_yticks([]); ax.set_ylabel(name, rotation=0, ha='right', va='center', fontsize=9)
            ax.set_xlim(0, DUR)
            f = f'{set_name}_{cid}_{k}.mp4'
            mux(S_['video'](cid), p, OUT / f)
            vids.append({'name': name, 'file': f, 'onsets': len(on)})
        axes[-1].set_xlabel('time (s)   ▼ detected onsets' + ('   dashed: annotated hits' if ann else ''))
        fig.tight_layout(); fig.savefig(OUT / f'{set_name}_{cid}.png', dpi=90); plt.close(fig)
        manifest.append({'set': set_name, 'id': cid, 'label': label, 'spec': f'{set_name}_{cid}.png',
                         'hits': len(ann), 'videos': vids})
        print(set_name, cid, label, [v['name'] for v in vids], flush=True)
(OUT / 'manifest.json').write_text(json.dumps(manifest, indent=1))
