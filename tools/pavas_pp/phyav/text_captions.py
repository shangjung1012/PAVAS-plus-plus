"""Text-control baseline: does MMAudio follow a caption that says how hard / heavy the impact is?
Builds memmap dirs that are copies (symlinks) of the PhyAV MMAudio cache except text_features, which are
re-encoded from the label plus a strength phrase chosen by the group's physical factor:
  pa_text_strong : velocity -> "..., thrown hard with great force, a loud impact"
                   mass     -> "..., the object is heavy and full, a heavy thud"
                   size     -> "..., a large object, a big impact"
  pa_text_weak   : velocity -> "..., very gently, a soft quiet tap" / mass -> "..., the object is empty and light, a
                   light tap" / size -> "..., a small object, a small light impact"
Also checks that re-encoding the plain label reproduces the cached features.
  python text_captions.py   (gpu5, pavas env)
"""
import csv, json, os, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, '/project/shangjung/MMAudio')
from mmaudio.model.utils.features_utils import FeaturesUtils

G = Path('/tmp/shangjung/phyav'); SRC = G / 'mmaudio_cache' / 'vgg-pa-test'
PHRASE = {'strong': {'velocity': 'thrown hard with great force, a loud impact',
                     'mass': 'the object is heavy and full, a heavy thud',
                     'size': 'a large object, a big impact'},
          'weak': {'velocity': 'very gently, a soft quiet tap',
                   'mass': 'the object is empty and light, a light tap',
                   'size': 'a small object, a small light impact'}}
rows = [r for r in csv.DictReader(open(G / 'mmaudio_cache' / 'vgg-pa-test.tsv'), delimiter='\t')]
factor = {r['id']: r['factor'] for r in csv.DictReader(open(G / 'pa-meta.tsv'), delimiter='\t')}
meta = json.load(open(SRC / 'meta.json'))
N, T, D = meta['text_features']['shape']
assert N == len(rows)
fu = FeaturesUtils(tod_vae_ckpt=None, enable_conditions=True,
                   synchformer_ckpt='/project/shangjung/PAVAS/ext_weights/synchformer_state_dict.pth', mode='16k').eval().cuda()


@torch.no_grad()
def enc(caps):
    return torch.cat([fu.encode_text(caps[i:i + 32]).float().cpu() for i in range(0, len(caps), 32)]).numpy()


old = np.memmap(SRC / 'text_features.memmap', dtype=np.float32, mode='r', shape=(N, T, D))
chk = enc([r['label'] for r in rows[:16]])
print('re-encode max abs diff vs cache:', float(np.abs(chk - old[:16]).max()), flush=True)
for kind, ph in PHRASE.items():
    out = G / 'text_cache' / f'pa_text_{kind}'; out.mkdir(parents=True, exist_ok=True)
    for f in SRC.iterdir():
        if f.name != 'text_features.memmap' and not (out / f.name).exists():
            os.symlink(f, out / f.name)
    caps = [f"{r['label']}, {ph[factor[r['id']]]}" for r in rows]
    mm = np.memmap(out / 'text_features.memmap', dtype=np.float32, mode='w+', shape=(N, T, D))
    mm[:] = enc(caps); mm.flush()
    print(kind, caps[0], '|', caps[-1], flush=True)
