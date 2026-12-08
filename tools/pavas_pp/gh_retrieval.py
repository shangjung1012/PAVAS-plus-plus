"""R1 retrieval baseline for Greatest Hits: paste real hit sounds at the contact times.

Bank: for every labelled event of the train videos, the denoised audio from 10 ms before the contact to the
next event (at most --max_s), faded, keyed by (material, action). Synthesis: for each clip of an events file
(gh_prepare.py / gh_events_edit.py), a snippet of the event's material and action is added at its contact time;
unlabelled events use the clip's most frequent material. No model, no video: with annotated contacts this is
an oracle for timing, with predicted contacts (gh_events_edit.py --contacts) it is a fair baseline.

  python gh_retrieval.py --root <vis-data-256> --events gh-test-events.json --out <dir> [--seed 0]
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from math import gcd
from scipy.signal import resample_poly

SR, DUR = 16000, 8.0


def load(path):
    w, sr = sf.read(str(path), dtype='float32', always_2d=True)
    w = w.mean(1)
    if sr != SR:
        g = gcd(sr, SR)
        w = resample_poly(w, SR // g, sr // g).astype(np.float32)
    return w


def read_events(p):
    ev = []
    for line in open(p):
        f = line.split()
        try:
            ev.append((float(f[0]), f[1], f[2]))
        except (ValueError, IndexError):
            continue
    return sorted(ev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--events', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max_s', type=float, default=0.6)
    ap.add_argument('--per_key', type=int, default=400)
    ap.add_argument('--val_every', type=int, default=18)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    root = Path(a.root)
    vids = sorted(v.strip() for v in open(root / 'train.txt') if v.strip())
    val = set(vids[a.val_every // 2::a.val_every])
    cand = defaultdict(list)
    for v in vids:
        if v in val or not (root / f'{v}_times.txt').exists():
            continue
        ev = read_events(root / f'{v}_times.txt')
        for k, (t, m, act) in enumerate(ev):
            if m == 'None':
                continue
            nxt = ev[k + 1][0] if k + 1 < len(ev) else t + a.max_s
            if nxt - t >= 0.12:
                cand[(m, act)].append((v, t, min(a.max_s, nxt - t)))
    bank, cache = defaultdict(list), {}
    pick = {k: rng.sample(v, min(len(v), a.per_key)) for k, v in sorted(cand.items())}
    for key, items in pick.items():
        for v, t, d in sorted(items):
            if v not in cache:
                if len(cache) > 8:
                    cache.clear()
                cache[v] = load(root / f'{v}_denoised.wav')
            w = cache[v]
            s, e = int((t - 0.01) * SR), int((t + d - 0.01) * SR)
            if s < 0 or e > len(w):
                continue
            x = w[s:e].copy()
            fi, fo = int(0.005 * SR), int(0.03 * SR)
            x[:fi] *= np.linspace(0, 1, fi); x[-fo:] *= np.linspace(1, 0, fo)
            bank[key].append(x)
    by_mat = defaultdict(list)
    for (m, act), xs in bank.items():
        by_mat[m] += xs
    allx = [x for xs in bank.values() for x in xs]
    print(f'bank: {len(allx)} snippets, {len(bank)} (material, action) keys, {len(by_mat)} materials', flush=True)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    n = int(SR * DUR)
    for cid, rec in sorted(json.load(open(a.events)).items()):
        ev = rec['events']
        mats = Counter(e[1] for e in ev if e[1] != 'None')
        main_m = mats.most_common(1)[0][0] if mats else None
        y = np.zeros(n + SR, np.float32)
        for t, m, act, *_ in ev:
            m = m if m != 'None' else main_m
            pool = bank.get((m, act)) or by_mat.get(m) or allx
            x = rng.choice(pool)
            s = int((t - 0.01) * SR)
            if s < 0:
                x, s = x[-s:], 0
            if s < n:
                y[s:s + len(x)] += x[:len(y) - s]
        y = y[:n]
        pk = float(np.abs(y).max())
        if pk > 0.99:
            y *= 0.99 / pk
        sf.write(str(out / f'{cid}.flac'), y, SR)
    print('wrote', out, flush=True)


if __name__ == '__main__':
    main()
