#!/usr/bin/env python3
"""Run PAVAS precompute/clip_patches/extract_clip_patches_mp.py with spawn-started DataLoader workers.

The original script decodes a pilot sample in the main process before the DataLoader forks its
workers; forked workers can then deadlock on locks/threads inherited from the parent (observed:
all workers asleep on futex, 0 batches after 4 h). 'spawn' starts clean workers. Same CLI and
outputs as the original; the PAVAS repo is not modified.
"""
import multiprocessing as mp
import runpy
import sys

SCRIPT = "/project/shangjung/PAVAS/precompute/clip_patches/extract_clip_patches_mp.py"

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    sys.argv = [SCRIPT] + sys.argv[1:]
    runpy.run_path(SCRIPT, run_name="__main__")
