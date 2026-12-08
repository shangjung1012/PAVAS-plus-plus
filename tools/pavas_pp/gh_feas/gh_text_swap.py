"""Text-swap baseline for the material axis on Greatest Hits: copies of the gh-test MMAudio cache whose
text_features say 'hitting <target> with a stick' for every clip (one dir per target material).
  python gh_text_swap.py --out /dev/shm/shangjung/feas/text_cache metal wood leaf ...
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, '/project/shangjung/MMAudio')
from mmaudio.model.utils.features_utils import FeaturesUtils

ap = argparse.ArgumentParser()
ap.add_argument('--src', default='/project/data/greatest_hits/pavaspp/mmaudio_cache/vgg-gh-test')
ap.add_argument('--out', required=True)
ap.add_argument('mats', nargs='+')
a = ap.parse_args()
SRC = Path(a.src)
meta = json.load(open(SRC / 'meta.json'))
N, T, D = meta['text_features']['shape']
fu = FeaturesUtils(tod_vae_ckpt=None, enable_conditions=True,
                   synchformer_ckpt='/project/shangjung/PAVAS/ext_weights/synchformer_state_dict.pth', mode='16k').eval().cuda()
old = np.memmap(SRC / 'text_features.memmap', dtype=np.float32, mode='r', shape=(N, T, D))
with torch.no_grad():
    chk = fu.encode_text(['hitting metal with a stick']).float().cpu().numpy()
print('sanity: clip0 label metal, max abs diff', float(np.abs(chk[0] - old[0]).max()), flush=True)
for m in a.mats:
    out = Path(a.out) / f'gh_text_{m}'
    out.mkdir(parents=True, exist_ok=True)
    for f in SRC.iterdir():
        if f.name != 'text_features.memmap' and not (out / f.name).exists():
            os.symlink(f, out / f.name)
    with torch.no_grad():
        e = fu.encode_text([f'hitting {m} with a stick']).float().cpu().numpy()
    mm = np.memmap(out / 'text_features.memmap', dtype=np.float32, mode='w+', shape=(N, T, D))
    mm[:] = e[0][None]
    mm.flush()
    print('wrote', out, flush=True)
