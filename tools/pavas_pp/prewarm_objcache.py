"""Fill the object-condition cache (env PAVAS_OBJ_CACHE) for one or more splits in parallel.
  PAVAS_OBJ_CACHE=<dir> python tools/pavas_pp/prewarm_objcache.py --ppe_root <ppe> \
      --tsv <mmaudio_cache>/vgg-train.tsv <mmaudio_cache>/vgg-val.tsv [-j 48] [--velocity_mode vector scalar]
Uses the same keyword arguments ExtractedVGG passes for impact20 (tv=64, 14x14 patches, patch attention on),
so the cache keys match the ones training computes."""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pavas'))
from core.data.extracted_vgg import _cached_object_inputs  # noqa: E402

PPE, MODE = None, None


def init(ppe, mode):
    global PPE, MODE
    PPE, MODE = ppe, mode


def work(vid):
    _cached_object_inputs(dict(video_id=vid, mass_root=f'{PPE}/mass', velocity_root=f'{PPE}/velocity',
                               seg_root=f'{PPE}/segmentation', tv=64, patch_grid_hw=(14, 14), enable_patch_attn=True,
                               velocity_mode=MODE, velocity_smooth_kernel=5))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ppe_root', required=True)
    ap.add_argument('--tsv', required=True, nargs='+')
    ap.add_argument('--velocity_mode', nargs='+', default=['vector', 'scalar'])
    ap.add_argument('-j', type=int, default=32)
    a = ap.parse_args()
    ids = [l.split('\t')[0] for t in a.tsv for l in open(t).read().splitlines()[1:] if l.strip()]
    for mode in a.velocity_mode:
        with Pool(a.j, initializer=init, initargs=(a.ppe_root, mode)) as p:
            for i, _ in enumerate(p.imap_unordered(work, ids, chunksize=8)):
                if i % 1000 == 0:
                    print(mode, i, len(ids), flush=True)
    print('done', len(ids), a.velocity_mode)
