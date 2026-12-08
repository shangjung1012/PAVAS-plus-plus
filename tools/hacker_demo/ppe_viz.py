"""What does PAVAS "see"? Render a clip with its PPE physics estimates and the generated audio.

Layout (1280x720, 15 fps):
  top-left   video with the SAM2 mask of every PPE object, its 2D centroid trail and bbox
  top-right  PPE readout: object prompt, VLM mass (kg), CUT3R speed at the cursor
  middle     per-object speed curve (8 fps PPE track); frames with no mask are shaded "no detection"
  bottom     log-mel spectrograms of GT / MMAudio / PAVAS (+ optional knob variants), synced cursor,
             GT hit annotations (Greatest Hits) as ticks
The soundtrack is one of the audio rows (--audio-track); the other tracks are muxed as extra mp4s.

  python ppe_viz.py --video V.mp4 --ppe PPE_ROOT --id CLIP_ID --out out.mp4 \
      --audio GT=gt.wav --audio MMAudio=mm.flac --audio PAVAS=pavas.flac [--hits hits.json] [--title "..."]
"""
import argparse
import csv
import glob
import json
import math
import os
import subprocess
import tempfile

import cv2
import librosa
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

FPS = 15
DUR = 8.0
PPE_FPS = 8  # PPE samples 64 frames over the 8 s clip
COLORS = [(255, 80, 80), (80, 200, 255), (120, 255, 120), (255, 200, 60)]


def read_video(path, n_frames, size):
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, k = [], 0
    ok, f = cap.read()
    while ok:
        frames.append(f)
        ok, f = cap.read()
    cap.release()
    out = []
    for i in range(n_frames):
        j = min(int(round(i / FPS * src_fps)), len(frames) - 1)
        out.append(cv2.cvtColor(cv2.resize(frames[j], size), cv2.COLOR_BGR2RGB))
    return out


def load_ppe(ppe, cid):
    """objects: list of {prompt, mass, masks[64] (label map or None), speed[63] (nan = missing)}"""
    mass_j = os.path.join(ppe, 'mass', cid, 'mass_estimation.json')
    masses = {}
    if os.path.exists(mass_j):
        me = json.load(open(mass_j)).get('mass_estimation', {})
        masses = {k: v.get('weight_kg') for k, v in me.items()}
    objs = []
    for sd in sorted(glob.glob(os.path.join(ppe, 'segmentation', cid, '*'))):
        k = os.path.basename(sd)
        try:
            prompt = json.load(open(os.path.join(sd, 'FL2_text_prompt', 'prompt.json')))['prompt']
        except Exception:
            prompt = f'object {k}'
        masks = []
        for fi in range(1, 65):
            p = os.path.join(sd, 'FL2_mask_data', f'mask_{fi:06d}.npz')
            masks.append(np.load(p)['mask'] if os.path.exists(p) else None)
        speed = np.full(64, np.nan)
        sp = os.path.join(ppe, 'velocity', cid, k, 'speeds', 'instant_speeds.csv')
        if os.path.exists(sp):
            for r in csv.DictReader(open(sp)):
                try:
                    v = float(r['speed_mps'])
                except (TypeError, ValueError):
                    continue
                t = int(r['to_frame'])
                if 0 <= t < 64:
                    speed[t] = v if np.isnan(speed[t]) else max(speed[t], v)
        mass = masses.get(prompt)
        if mass is None and len(masses) == 1:
            mass = next(iter(masses.values()))
        objs.append(dict(prompt=prompt, mass=mass, masks=masks, speed=speed))
    return objs, masses


def melspec(path):
    y, sr = librosa.load(path, sr=16000, mono=True, duration=DUR)
    y = np.pad(y, (0, max(0, int(DUR * sr) - len(y))))
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=160, n_mels=80, fmax=8000)
    return librosa.power_to_db(S, ref=1.0, top_db=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--ppe', required=True)
    ap.add_argument('--id', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--audio', action='append', default=[], help='NAME=path (row order = argument order)')
    ap.add_argument('--audio-track', default=None, help='soundtrack of the main mp4 (default: last --audio)')
    ap.add_argument('--hits', default=None, help='json {id: [hit times s]} (Greatest Hits)')
    ap.add_argument('--title', default='')
    a = ap.parse_args()

    tracks = [x.split('=', 1) for x in a.audio]
    specs = [(n, melspec(p)) for n, p in tracks]
    hits = json.load(open(a.hits)).get(a.id, []) if a.hits else []
    objs, masses = load_ppe(a.ppe, a.id)
    n_frames = int(DUR * FPS)

    W, H, DPI = 1280, 720, 100
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor='#111')
    n_spec = len(specs)
    vid_h = 0.50
    ax_v = fig.add_axes([0.01, 1 - vid_h - 0.06, 0.52, vid_h])
    ax_i = fig.add_axes([0.55, 1 - vid_h - 0.06, 0.44, vid_h])
    ax_s = fig.add_axes([0.07, 0.30, 0.90, 0.10])
    spec_h = 0.26 / max(n_spec, 1)
    ax_m = [fig.add_axes([0.07, 0.02 + (n_spec - 1 - i) * spec_h, 0.90, spec_h * 0.92]) for i in range(n_spec)]
    fig.text(0.01, 0.975, a.title, color='w', fontsize=13, weight='bold', va='top')
    for ax in [ax_v, ax_i]:
        ax.axis('off')

    # video size keeping aspect
    cap = cv2.VideoCapture(a.video)
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    vsize = (640, int(round(640 * vh / vw)))
    frames = read_video(a.video, n_frames, vsize)

    # centroid tracks (2D, from masks) for the trail
    cents = []
    for o in objs:
        c = []
        for m in o['masks']:
            if m is None or not (m > 0).any():
                c.append(None)
                continue
            ys, xs = np.nonzero(m)
            sx, sy = vsize[0] / m.shape[1], vsize[1] / m.shape[0]
            c.append((xs.mean() * sx, ys.mean() * sy, xs.min() * sx, ys.min() * sy, xs.max() * sx, ys.max() * sy))
        cents.append(c)

    # speed panel
    t_ppe = np.arange(64) / PPE_FPS
    ymax = 0.1
    for k, o in enumerate(objs):
        col = np.array(COLORS[k % 4]) / 255
        ax_s.plot(t_ppe, o['speed'], '-o', ms=2.5, color=col, lw=1.5, label=o['prompt'])
        if np.isfinite(o['speed']).any():
            ymax = max(ymax, np.nanmax(o['speed']) * 1.15)
        det = np.array([m is not None and (m > 0).any() for m in o['masks']])
        for i in range(64):
            if not det[i]:
                ax_s.axvspan(i / PPE_FPS, (i + 1) / PPE_FPS, color=col, alpha=0.12, lw=0)
    ax_s.set_xlim(0, DUR)
    ax_s.set_ylim(0, ymax)
    ax_s.set_ylabel('PPE speed\n(m/s)', color='w', fontsize=8)
    ax_s.tick_params(colors='#aaa', labelsize=7)
    ax_s.set_facecolor('#1a1a1a')
    if objs:
        ax_s.legend(loc='upper right', fontsize=7, facecolor='#222', labelcolor='w', framealpha=0.8)
    ax_s.text(0.005, 0.92, 'shaded = no mask (PPE sees nothing)', transform=ax_s.transAxes, color='#bbb', fontsize=7, va='top')
    for h in hits:
        ax_s.axvline(h, color='#ffd54f', lw=0.6, alpha=0.6)

    # spectrogram rows (shared color range)
    vmax = max(s.max() for _, s in specs) if specs else 0
    for ax, (name, S) in zip(ax_m, specs):
        ax.imshow(S, origin='lower', aspect='auto', extent=[0, DUR, 0, 80], cmap='magma', vmin=vmax - 80, vmax=vmax)
        ax.set_yticks([])
        ax.set_xlim(0, DUR)
        ax.tick_params(colors='#aaa', labelsize=7)
        ax.set_ylabel(name, color='w', fontsize=8, rotation=0, ha='right', va='center')
        for h in hits:
            ax.plot([h, h], [72, 80], color='#ffd54f', lw=1.2)
        if ax is not ax_m[-1]:
            ax.set_xticklabels([])
    if ax_m:
        ax_m[-1].set_xlabel('time (s)', color='#aaa', fontsize=7)

    cursors = [ax.axvline(0, color='#00e5ff', lw=1.2) for ax in [ax_s] + ax_m]
    im = ax_v.imshow(frames[0])
    info = ax_i.text(0.0, 1.0, '', color='w', fontsize=11, va='top', family='DejaVu Sans Mono', transform=ax_i.transAxes)

    tmp = tempfile.mkdtemp()
    silent = os.path.join(tmp, 'v.mp4')
    ff = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', f'{W}x{H}',
                           '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', silent],
                          stdin=subprocess.PIPE)
    trail = 12
    for i in range(n_frames):
        t = i / FPS
        pi = min(int(t * PPE_FPS), 63)
        img = frames[i].copy()
        lines = []
        for k, o in enumerate(objs):
            col = COLORS[k % 4]
            m = o['masks'][pi]
            if m is not None and (m > 0).any():
                mm = cv2.resize((m > 0).astype(np.uint8), vsize, interpolation=cv2.INTER_NEAREST).astype(bool)
                img[mm] = (0.45 * img[mm] + 0.55 * np.array(col)).astype(np.uint8)
            c = cents[k][pi]
            if c is not None:
                cv2.rectangle(img, (int(c[2]), int(c[3])), (int(c[4]), int(c[5])), col, 2)
            pts = [cents[k][j] for j in range(max(0, pi - trail), pi + 1) if cents[k][j] is not None]
            for p0, p1 in zip(pts[:-1], pts[1:]):
                cv2.line(img, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), col, 2)
            if c is not None:
                cv2.circle(img, (int(c[0]), int(c[1])), 5, (255, 255, 255), -1)
            sp = o['speed'][pi]
            mass = f"{o['mass']:.2f} kg" if isinstance(o['mass'], (int, float)) else 'n/a'
            lines.append(f"[{k}] {o['prompt'][:24]}\n    VLM mass : {mass}\n    speed    : "
                         + (f'{sp:5.2f} m/s' if np.isfinite(sp) else '  --  (no track)'))
        if not objs:
            lines.append('PPE found no moving object')
        im.set_data(img)
        info.set_text(f't = {t:4.2f} s   (PPE frame {pi + 1}/64)\n\n' + '\n\n'.join(lines))
        for cu in cursors:
            cu.set_xdata([t, t])
        fig.canvas.draw()
        ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    ff.stdin.close()
    ff.wait()
    plt.close(fig)

    # mux soundtracks: main mp4 with --audio-track, plus <out>_<name>.mp4 for every track
    names = [n for n, _ in tracks]
    main_name = a.audio_track or (names[-1] if names else None)
    for n, p in tracks:
        outs = [os.path.splitext(a.out)[0] + f'_{n}.mp4']
        if n == main_name:
            outs.append(a.out)
        for o in outs:
            subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', silent, '-i', p, '-map', '0:v', '-map', '1:a',
                            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-t', str(DUR), o], check=True)
    if not tracks:
        os.replace(silent, a.out)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
