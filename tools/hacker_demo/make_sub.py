"""Subset a precomputed PAVAS eval split (MMAudio memmap rows are positional, so the tsv cannot just be filtered).
python make_sub.py SRC_ROOT DST_ROOT TAG ID [ID ...]"""
import sys, os, torch
import pandas as pd
from tensordict import TensorDict
src, dst, tag, ids = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
mc = f'{src}/mmaudio_cache'
df = pd.read_csv(f'{mc}/vgg-{tag}.tsv', sep='\t')
pos = {i: k for k, i in enumerate(df['id'])}
miss = [i for i in ids if i not in pos]
assert not miss, f'missing {miss}'
idx = [pos[i] for i in ids]
td = TensorDict.load_memmap(f'{mc}/vgg-{tag}')
os.makedirs(f'{dst}/mmaudio_cache', exist_ok=True)
it = torch.tensor(idx)
sub = TensorDict({k: td[k][it].clone() for k in td.keys()}, batch_size=[len(idx)])
sub.memmap_(f'{dst}/mmaudio_cache/vgg-{tag}')
df.iloc[idx].to_csv(f'{dst}/mmaudio_cache/vgg-{tag}.tsv', sep='\t', index=False)
for d in ['clip_patches', 'ppe', 'av_benchmark_cache', 'gt_audio', 'video']:
    if os.path.exists(f'{src}/{d}') and not os.path.exists(f'{dst}/{d}'):
        os.symlink(f'{src}/{d}', f'{dst}/{d}')
print(dst, len(idx), list(sub.keys()), sub['clip_features'].shape)
