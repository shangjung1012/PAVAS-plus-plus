"""Greatest Hits (Owens et al. 2016) clips for PAVAS++ / the event-conditioned final project.

Cuts 8 s windows from the *_denoised.mp4 (video + denoised audio) into VGGSound-style clips:
  <out>/video/<clip_id>.mp4            h264 + mono 44.1 kHz AAC, 8.0 s   (clip_id = gh_<video>_<start*10>)
  <out>/gh-<split>.tsv                 id, label  (caption names the window's main material)
  <out>/gh-<split>-events.json         {clip_id: {"vid", "start", "events": [[t, material, action, reaction], ...]}}
                                       t in s relative to the clip; fields are 'None' where unlabelled
  <out>/gh-test-hits.json              {clip_id: [t, ...]}   (test only; read by gh_onset_metrics.py)

Splits (official train.txt / test.txt of vis-data-256):
  test   one window per test video: the 8 s window with the most annotated events (step 0.5 s)
  val    same rule, on every --val_every-th train video (held out from train)
  train  every other train video, windows every --step s (plus one flush with the end), >= --min_events each

  python tools/pavas_pp/gh_prepare.py --root /project/data/greatest_hits/vis-data-256 \
      --out /project/data/greatest_hits/pavaspp [--split test|val|train|all] [--workers 8]
"""
import argparse
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DUR = 8.0


def read_events(p):
    """[(time, material, action, reaction)]; missing columns -> 'None'."""
    ev = []
    for line in open(p):
        f = line.split()
        if not f:
            continue
        try:
            t = float(f[0])
        except ValueError:
            continue
        f = f[1:4] + ['None'] * (4 - len(f))
        ev.append((t, f[0], f[1], f[2]))
    return sorted(ev)


def duration(p):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(p)],
                       capture_output=True, text=True)
    return float(r.stdout.strip())


def best_window(ev, dur):
    best, bs = -1, 0.0
    s = 0.0
    while s + DUR <= dur + 1e-6:
        n = sum(1 for e in ev if s + 0.5 <= e[0] <= s + DUR - 0.5)
        if n > best:
            best, bs = n, s
        s += 0.5
    return bs, best


def grid_windows(dur, step):
    out, s = [], 0.0
    while s + DUR <= dur + 1e-6:
        out.append(s)
        s += step
    last = max(0.0, round((dur - DUR) * 10 - 0.5) / 10)   # flush with the end, on the 0.1 s id grid
    if dur >= DUR and (not out or last - out[-1] >= step / 2):
        out.append(last)
    return out


def cut(src, dst, s):
    if dst.exists():
        return
    tmp = dst.with_suffix('.tmp.mp4')
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-ss', f'{s:.3f}', '-t', f'{DUR}', '-i', str(src),
                    '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast', '-pix_fmt', 'yuv420p',
                    '-c:a', 'aac', '-b:a', '192k', '-ar', '44100', '-ac', '1', str(tmp)], check=True)
    tmp.rename(dst)


def one(args):
    root, out, vid, mode, step, min_events = args
    src = root / f'{vid}_denoised.mp4'
    hf = root / f'{vid}_times.txt'
    if not src.exists() or not hf.exists():
        return []
    ev = read_events(hf)
    dur = duration(src)
    if mode == 'best':
        s, n = best_window(ev, dur)
        starts = [s] if n >= 2 else []
    else:
        starts = [s for s in grid_windows(dur, step) if sum(1 for e in ev if s <= e[0] < s + DUR) >= min_events]
    res = []
    for s in starts:
        cid = f'gh_{vid}_{int(round(s * 10)):04d}'
        cut(src, out / 'video' / f'{cid}.mp4', s)
        # same membership rule as the original test prep (closed interval), so test ids/labels are unchanged
        win = [(round(t - s, 4), m, a, r) for t, m, a, r in ev if s <= t <= s + DUR]
        mats = Counter(m for _, m, _, _ in win if m != 'None')
        mat = mats.most_common(1)[0][0] if mats else None
        label = f'hitting {mat} with a stick' if mat else 'hitting objects with a stick'
        res.append((cid, label, {'vid': vid, 'start': s, 'events': win}))
    return res


def run(root, out, name, vids, mode, a):
    with ThreadPoolExecutor(a.workers) as ex:
        res = [r for rs in ex.map(one, [(root, out, v, mode, a.step, a.min_events) for v in vids]) for r in rs]
    res.sort(key=lambda r: r[0])
    with open(out / f'gh-{name}.tsv', 'w') as f:
        f.write('id\tlabel\n')
        for cid, label, _ in res:
            f.write(f'{cid}\t{label}\n')
    json.dump({cid: e for cid, _, e in res}, open(out / f'gh-{name}-events.json', 'w'))
    if name == 'test':
        json.dump({cid: [t for t, *_ in e['events']] for cid, _, e in res}, open(out / 'gh-test-hits.json', 'w'), indent=1)
    n = sum(len(e['events']) for *_, e in res)
    mixed = sum(1 for *_, e in res if len({m for _, m, _, _ in e['events'] if m != 'None'}) > 1)
    print(f'{name}: {len(res)} clips from {len(vids)} videos, {n} events ({n / max(1, len(res)):.1f}/clip), '
          f'{mixed} multi-material; labels: {Counter(l for _, l, _ in res).most_common(5)}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='test', choices=['test', 'val', 'train', 'all'])
    ap.add_argument('--val_every', type=int, default=18, help='every k-th train video (sorted) is held out as val')
    ap.add_argument('--step', type=float, default=4.0, help='train window step in s')
    ap.add_argument('--min_events', type=int, default=1)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    (out / 'video').mkdir(parents=True, exist_ok=True)
    rd = lambda n: sorted(v.strip() for v in open(root / n) if v.strip())
    tr_all, te = rd('train.txt'), rd('test.txt')
    val = tr_all[a.val_every // 2::a.val_every]
    tr = [v for v in tr_all if v not in set(val)]
    if a.split in ('test', 'all'):
        run(root, out, 'test', te, 'best', a)
    if a.split in ('val', 'all'):
        run(root, out, 'val', val, 'best', a)
    if a.split in ('train', 'all'):
        run(root, out, 'train', tr, 'grid', a)


if __name__ == '__main__':
    main()
