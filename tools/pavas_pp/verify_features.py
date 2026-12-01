"""Verify extracted features on the NAS.

python verify_features.py mmaudio <input tsv> <cache dir> <split> [extraction log]
python verify_features.py clip    <input tsv> <clip_patches/<split> dir>
Exit code 0 only if everything checks out.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def ids_of(tsv):
    return pd.read_csv(tsv, sep="\t", dtype={"id": str})["id"].tolist()


def silent_ids(log):
    """Ids MMAudio itself drops because their audio is silent (expected, not a failure)."""
    if not log or not Path(log).exists():
        return set()
    text = Path(log).read_text(errors="ignore")
    return set(re.findall(r"Error loading video (\S+): Audio is silent", text))


def check_mmaudio(tsv, cache_dir, split, log=None):
    want = set(ids_of(tsv))
    out_tsv = Path(cache_dir) / f"vgg-{split}.tsv"
    got = ids_of(out_tsv)
    missing = want - set(got)
    silent = missing & silent_ids(log)
    print(f"[mmaudio {split}] input={len(want)} output={len(got)} missing={len(missing)} "
          f"(silent audio, skipped by MMAudio: {len(silent)}; unexplained: {len(missing - silent)})")
    if silent:
        (Path(cache_dir) / f"vgg-{split}-silent_skipped.txt").write_text("\n".join(sorted(silent)) + "\n")
    td_dir = Path(cache_dir) / f"vgg-{split}"
    meta = json.loads((td_dir / "meta.json").read_text())
    ok = len(missing - silent) == 0
    for name in ["mean", "std", "clip_features", "sync_features", "text_features"]:
        f = td_dir / f"{name}.memmap"
        shape = meta[name]["shape"]
        dtype = np.dtype(meta[name]["dtype"].replace("torch.", ""))
        expect = int(np.prod(shape)) * dtype.itemsize
        arr = np.memmap(f, dtype=dtype, mode="r", shape=tuple(shape))
        zero_rows = int((~arr.reshape(shape[0], -1).any(axis=1)).sum())
        good = f.stat().st_size == expect and shape[0] == len(got) and zero_rows == 0
        ok &= good
        print(f"  {name:14s} shape={shape} bytes={f.stat().st_size} expect={expect} zero_rows={zero_rows} {'OK' if good else 'BAD'}")
    return ok


def check_clip(tsv, out_dir):
    want = set(ids_of(tsv))
    got = ids_of(Path(out_dir) / "vgg-patches.tsv")
    arr = np.load(Path(out_dir) / "vgg-patches" / "clip_patches.npy", mmap_mode="r")
    missing = want - set(got)
    zero = []
    for s in range(0, arr.shape[0], 64):
        blk = np.asarray(arr[s:s + 64]).reshape(min(64, arr.shape[0] - s), -1)
        zero += [got[s + i] for i in np.where(~blk.any(axis=1))[0]]
    ok = not missing and not zero and arr.shape[0] == len(got)
    print(f"[clip] input={len(want)} output={len(got)} shape={arr.shape} missing={len(missing)} all_zero={len(zero)} {'OK' if ok else 'BAD'}")
    if zero:
        print("  all-zero ids (first 20):", zero[:20])
    return ok


if __name__ == "__main__":
    kind = sys.argv[1]
    ok = check_mmaudio(*sys.argv[2:6]) if kind == "mmaudio" else check_clip(*sys.argv[2:4])
    sys.exit(0 if ok else 1)
