"""Paired physics sensitivity on PhyAV-Sound groups: does the generated audio get louder when the real one does?

Each group has videos of the same action under condition a and condition b (e.g. bin released gently /
thrown hard, box thrown empty / full of books). Per clip, over the clip's real duration (videos were padded
to 8 s), we measure
  peak  : max level of 50 ms RMS frames (dB)  -- impact loudness
  rms   : RMS level over the clip (dB)
  floor : 10th percentile of the 50 ms frame levels (dB)  -- background between impacts
  contrast = peak - floor                                  -- how much the impact stands out
Per group and source (GT or a model run): delta = mean(b) - mean(a)  (dB), 95% bootstrap CI over clips.
Across groups: sign agreement with GT, Pearson r with GT deltas, and the slope of model vs GT deltas
(1 = reproduces the real level difference, 0 = ignores the physical change).
  python pair_level.py --meta pa-meta.tsv --gt <gt_audio dir> --run name=<dir with <id>.flac> ... [--out r.json]
"""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np

SR, FR = 16000, 800   # 50 ms frames


def levels(p, dur):
    y, _ = librosa.load(p, sr=SR, duration=min(8.0, dur))
    if len(y) < FR:
        y = np.pad(y, (0, FR - len(y)))
    fr = librosa.util.frame(y, frame_length=FR, hop_length=FR // 2)
    f = 10 * np.log10((fr ** 2).mean(0) + 1e-10)
    return float(f.max()), float(10 * np.log10((y ** 2).mean() + 1e-10)), float(np.percentile(f, 10))


def boot(a, b, n=2000, rng=np.random.default_rng(0)):
    d = [rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(n)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--meta', required=True)
    ap.add_argument('--gt', required=True)
    ap.add_argument('--run', action='append', default=[])
    ap.add_argument('--out')
    a = ap.parse_args()
    rows = [l.rstrip('\n').split('\t') for l in open(a.meta)][1:]
    meta = {r[0]: dict(gid=r[1], side=r[2], factor=r[3], dur=float(r[4])) for r in rows}
    srcs = {'GT': Path(a.gt)} | {r.split('=', 1)[0]: Path(r.split('=', 1)[1]) for r in a.run}
    res = {}
    for name, d in srcs.items():
        lv = {}
        for i, m in meta.items():
            p = next((d / f'{i}{e}' for e in ('.flac', '.wav') if (d / f'{i}{e}').exists()), None)
            if p is not None:
                lv[i] = levels(p, m['dur'])
        g = {}
        for gid in sorted({m['gid'] for m in meta.values()}):
            out = {'factor': next(m['factor'] for m in meta.values() if m['gid'] == gid)}
            for k, key in enumerate(('peak', 'rms', 'floor', 'contrast')):
                pick = (lambda v: v[0] - v[2]) if key == 'contrast' else (lambda v, k=k: v[k])
                xa = np.array([pick(lv[i]) for i, m in meta.items() if m['gid'] == gid and m['side'] == 'a' and i in lv])
                xb = np.array([pick(lv[i]) for i, m in meta.items() if m['gid'] == gid and m['side'] == 'b' and i in lv])
                if len(xa) and len(xb):
                    out[key] = float(xb.mean() - xa.mean()); out[key + '_ci'] = boot(xa, xb); out['n'] = (len(xa), len(xb))
            g[gid] = out
        res[name] = {'clips': len(lv), 'groups': g}
    gt = res['GT']['groups']
    print(f'{"source":16s} clips | ' + ' | '.join(f'{k}: sign agree  r   slope  |err|' for k in ('peak', 'rms', 'contrast')))
    for name, r in res.items():
        line = f'{name:16s} {r["clips"]:5d} | '
        r['summary'] = {}
        for key in ('peak', 'rms', 'contrast'):
            ids = [x for x in gt if key in gt[x] and key in r['groups'].get(x, {})]
            x = np.array([gt[i][key] for i in ids]); y = np.array([r['groups'][i][key] for i in ids])
            sig = [i for i in ids if gt[i][key + '_ci'][0] > 0 or gt[i][key + '_ci'][1] < 0]   # GT difference significant
            agree = sum(np.sign(gt[i][key]) == np.sign(r['groups'][i][key]) for i in sig)
            rr = float(np.corrcoef(x, y)[0, 1]); slope = float(np.polyfit(x, y, 1)[0]); err = float(np.abs(y - x).mean())
            r['summary'][key] = dict(sign_agree=int(agree), n_sig=len(sig), r=rr, slope=slope, abs_err=err)
            line += f'{key}: {agree:2d}/{len(sig):2d}  {rr:+.2f} {slope:+.2f} {err:5.2f} | '
        print(line)
    print('\nmean |delta floor| over groups (dB; GT background barely moves):',
          {n: round(float(np.mean([abs(g['floor']) for g in r['groups'].values() if 'floor' in g])), 2) for n, r in res.items()})
    print('\nper group delta b-a (peak dB):')
    print(f'{"group":22s} {"factor":8s} ' + ' '.join(f'{n[:10]:>10s}' for n in res))
    for gid in gt:
        print(f'{gid:22s} {gt[gid]["factor"]:8s} ' + ' '.join(f'{res[n]["groups"].get(gid, {}).get("peak", np.nan):+10.2f}' for n in res))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
