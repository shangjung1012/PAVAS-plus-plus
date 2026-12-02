"""Synthesize the post-hoc EMA weights of a finished run (what train.py does at the end).

  python tools/pavas_pp/synth_ema.py --config train/pavaspp_impact20 --run_dir <run dir> [--sigma 0.05]
writes <run_dir>/<exp_id>_ema_final.pth; --step N synthesises the EMA as of step N (early stopping), --out sets the file
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pavas'))
from hydra import compose, initialize_config_dir  # noqa: E402

from core.utils.synthesize_ema import synthesize_ema  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--config', required=True)
ap.add_argument('--run_dir', required=True)
ap.add_argument('--exp_id', default=None)
ap.add_argument('--sigma', type=float, default=None)
ap.add_argument('--step', type=int, default=None)
ap.add_argument('--out', default=None)
a = ap.parse_args()
run = Path(a.run_dir)
exp = a.exp_id or run.name
with initialize_config_dir(str(ROOT / 'configs'), version_base=None):
    cfg = compose(config_name=a.config, overrides=[f'exp_id={exp}', f'ema.checkpoint_folder={run}/ema_ckpts',
                                                   'feat_root=/x', 'ppe_root=/x', 'gt_root=/x'])
sigma = a.sigma if a.sigma is not None else cfg.ema.default_output_sigma
sd = synthesize_ema(cfg, sigma, step=a.step)
assert sd is not None, 'no EMA checkpoints'
out = Path(a.out) if a.out else run / f'{exp}_ema_final.pth'
torch.save(sd, out)
print(f'sigma={sigma} step={a.step}: {len(sd)} tensors -> {out}')
