"""Greatest Hits (Owens et al. 2016) test clips for PAVAS++ evaluation.

For every test video (vis-data-256/test.txt) pick the 8 s window with the most annotated hits
(hits inside [0.5, 7.5] s of the window, step 0.5 s), cut it from the *_denoised.mp4 (video +
denoised audio) into a VGGSound-style clip, and write
  <out>/video/<clip_id>.mp4                     h264 + mono 44.1 kHz AAC, 8.0 s
  <out>/gh-test.tsv                             id, label (text prompt from the window's main material)
  <out>/gh-test-hits.json                       {clip_id: [hit times in s, relative to the clip]}

  python tools/pavas_pp/gh_prepare.py --root /project/data/greatest_hits/vis-data-256 \
      --out /project/data/greatest_hits/pavaspp [--workers 8]
"""
import argparse
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DUR = 8.0


def read_hits(p):
    hits = []
    for line in open(p):
        f = line.split()
        if not f:
            continue
        try:
            hits.append((float(f[0]), f[1] if len(f) > 1 else 'None'))
        except ValueError:
            continue
    return hits


def duration(p):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(p)],
                       capture_output=True, text=True)
    return float(r.stdout.strip())


def best_window(hits, dur):
    best, bs = -1, 0.0
    s = 0.0
    while s + DUR <= dur + 1e-6:
        n = sum(1 for t, _ in hits if s + 0.5 <= t <= s + DUR - 0.5)
        if n > best:
            best, bs = n, s
        s += 0.5
    return bs, best


def one(args):
    root, out, vid = args
    src = root / f'{vid}_denoised.mp4'
    hf = root / f'{vid}_times.txt'
    if not src.exists() or not hf.exists():
        return None
    hits = read_hits(hf)
    s, n = best_window(hits, duration(src))
    if n < 2:
        return None
    cid = f'gh_{vid}_{int(round(s * 10)):04d}'
    dst = out / 'video' / f'{cid}.mp4'
    if not dst.exists():
        tmp = dst.with_suffix('.tmp.mp4')
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-ss', f'{s:.3f}', '-t', f'{DUR}', '-i', str(src),
                        '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast', '-pix_fmt', 'yuv420p',
                        '-c:a', 'aac', '-b:a', '192k', '-ar', '44100', '-ac', '1', str(tmp)], check=True)
        tmp.rename(dst)
    rel = sorted(t - s for t, _ in hits if s <= t <= s + DUR)
    mats = Counter(m for t, m in hits if s <= t <= s + DUR and m != 'None')
    mat = mats.most_common(1)[0][0] if mats else None
    label = f'hitting {mat} with a stick' if mat else 'hitting objects with a stick'
    return cid, label, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    (out / 'video').mkdir(parents=True, exist_ok=True)
    vids = [v.strip() for v in open(root / 'test.txt') if v.strip()]
    with ThreadPoolExecutor(a.workers) as ex:
        res = [r for r in ex.map(one, [(root, out, v) for v in vids]) if r is not None]
    res.sort()
    with open(out / 'gh-test.tsv', 'w') as f:
        f.write('id\tlabel\n')
        for cid, label, _ in res:
            f.write(f'{cid}\t{label}\n')
    json.dump({cid: rel for cid, _, rel in res}, open(out / 'gh-test-hits.json', 'w'), indent=1)
    n = sum(len(r) for _, _, r in res)
    print(f'{len(res)}/{len(vids)} clips, {n} hits ({n / max(1, len(res)):.1f}/clip); labels: '
          f'{Counter(l for _, l, _ in res).most_common(6)}')


if __name__ == '__main__':
    main()
