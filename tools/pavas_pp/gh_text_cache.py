"""Copy of an MMAudio feature cache with every clip's text features replaced by one caption.

Everything except text_features.memmap is symlinked. Used for
  B1 (captions without material):   --caption "hitting objects with a stick"  -> vgg-gh-<split>-generic
  text-swap baseline:               --caption "hitting metal with a stick"    -> vgg-gh-test-txt-metal

  python gh_text_cache.py --src <cache>/vgg-gh-train --out <cache>/vgg-gh-train-generic \
      --caption "hitting objects with a stick" [--src ... --out ... (repeatable, same caption)]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.environ.get('MMAUDIO_ROOT', '/project/shangjung/MMAudio'))
from mmaudio.model.utils.features_utils import FeaturesUtils  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--src', action='append', required=True)
ap.add_argument('--out', action='append', required=True)
ap.add_argument('--caption', required=True)
ap.add_argument('--synchformer', default='/project/shangjung/PAVAS/ext_weights/synchformer_state_dict.pth')
a = ap.parse_args()
assert len(a.src) == len(a.out)
fu = FeaturesUtils(tod_vae_ckpt=None, enable_conditions=True, synchformer_ckpt=a.synchformer, mode='16k').eval().cuda()
with torch.no_grad():
    e = fu.encode_text([a.caption]).float().cpu().numpy()[0]
for src, out in zip(a.src, a.out):
    src, out = Path(src), Path(out)
    n, t, d = json.load(open(src / 'meta.json'))['text_features']['shape']
    assert e.shape == (t, d), (e.shape, t, d)
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name != 'text_features.memmap' and not (out / f.name).exists():
            os.symlink(f.resolve(), out / f.name)
    mm = np.memmap(out / 'text_features.memmap', dtype=np.float32, mode='w+', shape=(n, t, d))
    mm[:] = e[None]
    mm.flush()
    print(f'wrote {out} ({n} clips, caption {a.caption!r})', flush=True)
