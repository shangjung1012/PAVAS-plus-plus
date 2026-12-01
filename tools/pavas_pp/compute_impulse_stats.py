"""PAVAS++: statistics of the per-object, per-frame physics inputs on a training split.

Uses the same loaders as training (vector velocity mode) and the model's impulse definition
(MMAudio.impulse_raw: J = m * |v_t - v_{t-1}| on frames where the object is present in both).
Prints log1p(J) mean/std for object_cond.impulse.{log_mean,log_std}, plus smoothed-speed stats.

  python tools/pavas_pp/compute_impulse_stats.py --tsv <mmaudio_cache>/vgg-train.tsv \
      --ppe_root <ppe_root> [--kernel 5] [--workers 16] [--out stats/pavaspp_impulse_train.json]
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pavas'))
from core.data.object_conditions import build_vggsound_val_inputs_all_prompts  # noqa: E402

ARGS = None


def impulse_raw(vel, mass, pres, mass_clip=10000.0):
    """Same as MMAudio.impulse_raw, for one sample: vel (O,T,C), mass (O,1), pres (O,T)."""
    v = vel[..., 1:4] if vel.shape[-1] >= 4 else vel[..., 0:1]
    valid = pres[:, 1:] & pres[:, :-1]
    dv = (v[:, 1:] - v[:, :-1]).float().norm(dim=-1) * valid.float()
    dv = F.pad(dv, (1, 0))
    valid = F.pad(valid, (1, 0), value=False)
    m = mass[..., 0:1].float().clamp(0.0, mass_clip)
    return m * dv, valid


def one(video_id):
    try:
        s = build_vggsound_val_inputs_all_prompts(
            video_id, mass_root=f'{ARGS.ppe_root}/mass', velocity_root=f'{ARGS.ppe_root}/velocity',
            seg_root=f'{ARGS.ppe_root}/segmentation', tv=64, enable_patch_attn=False,
            velocity_mode='vector', velocity_smooth_kernel=ARGS.kernel)
    except Exception:
        return None
    if s.velocity_f is None or s.mass_f is None:
        return None
    pres = s.presence if s.presence is not None else ~s.velocity_missing
    J, valid = impulse_raw(s.velocity_f, s.mass_f, pres)
    return (torch.log1p(J[valid]).numpy(), s.velocity_f[..., 0][pres].numpy(), J[valid].numpy())


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument('--tsv', required=True)
    ap.add_argument('--ppe_root', required=True)
    ap.add_argument('--kernel', type=int, default=5)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--out', default=None)
    ARGS = ap.parse_args()
    ids = [l.split('\t')[0] for l in open(ARGS.tsv).read().splitlines()[1:] if l.strip()]
    logj, spd, rawj = [], [], []
    n_ok = 0
    with ProcessPoolExecutor(ARGS.workers) as ex:
        for r in ex.map(one, ids, chunksize=32):
            if r is None:
                continue
            n_ok += 1
            logj.append(r[0]); spd.append(r[1]); rawj.append(r[2])
    logj, spd, rawj = np.concatenate(logj), np.concatenate(spd), np.concatenate(rawj)
    out = {
        'clips': n_ok, 'smooth_kernel': ARGS.kernel,
        'impulse': {'log_mean': float(logj.mean()), 'log_std': float(logj.std()), 'frames': int(logj.size),
                    'raw_percentiles': {str(p): float(np.percentile(rawj, p)) for p in (50, 90, 99, 99.9)}},
        'speed_smoothed': {'mean': float(spd.mean()), 'std': float(spd.std()), 'frames': int(spd.size)},
    }
    print(json.dumps(out, indent=2))
    if ARGS.out:
        Path(ARGS.out).write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
