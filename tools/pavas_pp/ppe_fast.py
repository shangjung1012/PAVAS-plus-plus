#!/usr/bin/env python3
"""PAVAS run_ppe_pipeline.py with in-process CUT3R velocity estimation.

Same CLI as precompute/ppe/scripts/run_ppe_pipeline.py. The only change: instead of
spawning one `run_velocity_estimation.py` subprocess per (video, prompt) — which reloads the
3.2 GB CUT3R checkpoint and re-runs the full 3D reconstruction every time — velocity runs
in this process, using the unmodified `cut3r_vgg_instant_velocity.run_inference`, with
  * the CUT3R model loaded once per process, and
  * the CUT3R reconstruction (`inference(views, model)`) computed once per video and reused
    for all of that video's prompts. Reconstruction depends only on the frames; masks and
    prompt text are applied afterwards, so per-prompt outputs are unchanged.
Discovery / mass / segmentation / validation still run exactly as in the original pipeline.
No file in the PAVAS repo is modified.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PPE = Path("/project/shangjung/PAVAS/precompute/ppe")
CUT3R = PPE / "cut3r"
MODEL_PATH = os.environ.get("PAVAS_CUT3R_MODEL_PATH") or str(CUT3R / "src" / "cut3r_512_dpt_4_64.pth")

sys.path.insert(0, str(PPE / "scripts"))
sys.path.insert(0, str(CUT3R))

import run_ppe_pipeline as pipeline  # noqa: E402

_V = None                     # cut3r_vgg_instant_velocity module, imported lazily
_model_cache: dict = {}
_infer_cache = {"key": None, "value": None}
_current_key = [None]
stats = {"prompts": 0, "reconstructions": 0, "seconds": 0.0}


def _setup_cut3r():
    """Import the original velocity module and wrap model loading / inference with caches."""
    global _V
    if _V is not None:
        return _V
    cwd = os.getcwd()
    os.chdir(CUT3R)
    try:
        import cut3r_vgg_instant_velocity as V
        V.add_path_to_dust3r(MODEL_PATH)
        import src.dust3r.model as M
        import src.dust3r.inference as I
    finally:
        os.chdir(cwd)

    orig_from_pretrained = M.ARCroco3DStereo.from_pretrained
    orig_inference = I.inference

    def cached_from_pretrained(path, *a, **k):
        if path not in _model_cache:
            _model_cache[path] = orig_from_pretrained(path, *a, **k)
        return _model_cache[path]

    def cached_inference(views, model, device, verbose=True):
        if _infer_cache["key"] != _current_key[0]:
            _infer_cache["value"] = None  # free the previous video first
            _infer_cache["value"] = orig_inference(views, model, device, verbose)
            _infer_cache["key"] = _current_key[0]
            stats["reconstructions"] += 1
        return _infer_cache["value"]

    M.ARCroco3DStereo.from_pretrained = staticmethod(cached_from_pretrained)
    I.inference = cached_inference
    _V = V
    return V


def velocity_in_process(cmd: list[str]) -> None:
    """Execute a `run_velocity_estimation.py` command line in-process (same defaults)."""
    p = argparse.ArgumentParser()
    for flag in ["--seq-path", "--mask-path", "--prompt-path", "--output-dir"]:
        p.add_argument(flag, required=True)
    p.add_argument("--prompt-id", default="")
    a, _ = p.parse_known_args(cmd[2:])
    # Defaults of run_velocity_estimation.py -> cut3r_vgg_instant_velocity.py
    ns = argparse.Namespace(
        model_path=MODEL_PATH, seq_path=a.seq_path, device="cuda", size=512,
        vis_threshold=0.7, output_dir=a.output_dir, mask_path=a.mask_path,
        prompt_path=a.prompt_path, save_summaries=False, fps=8.0,
        save_instance_points=False, points_stride=1, prompt_id=a.prompt_id)
    V = _setup_cut3r()
    t0 = time.time()
    cwd = os.getcwd()
    try:
        os.makedirs(ns.output_dir, exist_ok=True)
        os.chdir(CUT3R)  # the original wrapper runs the script with cwd=cut3r
        _current_key[0] = (os.path.abspath(ns.seq_path), ns.size)
        V.run_inference(ns)
    except Exception as exc:  # keep the pipeline's failure handling
        print(f"[ppe_fast] velocity failed: {exc!r}", flush=True)
        raise subprocess.CalledProcessError(1, cmd) from exc
    finally:
        os.chdir(cwd)
    stats["prompts"] += 1
    stats["seconds"] += time.time() - t0


_orig_run = pipeline.run


def run(cmd: list[str], env: dict[str, str]) -> None:
    if len(cmd) > 1 and cmd[1].endswith("run_segmentation.py") and "--manifest-out" in cmd:
        # The manifest file name is fixed (manifest_split_0.json), so give each process its own
        # directory: several ppe_fast processes may share one shard work dir (PPE_INCLUDE chunks).
        i = cmd.index("--manifest-out") + 1
        cmd = list(cmd)
        cmd[i] = str(Path(cmd[i]) / f"{os.uname().nodename.split('.')[0]}_{os.getpid()}")
    if len(cmd) > 1 and cmd[1].endswith("run_velocity_estimation.py"):
        print("Running (in-process):", " ".join(cmd), flush=True)
        velocity_in_process(cmd)
        return
    _orig_run(cmd, env)


pipeline.run = run

# PPE_INCLUDE=<file of video ids>: restrict this run to those videos of the shard (chunked runs;
# several processes, possibly on several nodes, then work on disjoint chunks of one shard).
_INCLUDE = os.environ.get("PPE_INCLUDE")
if _INCLUDE:
    _ids = {l.strip() for l in open(_INCLUDE) if l.strip()}
    _orig_parse = pipeline.parse_videos

    def parse_videos(*a, **k):
        return [(i, v) for i, v in _orig_parse(*a, **k) if i in _ids]

    pipeline.parse_videos = parse_videos


class _JsonShim:
    """Echo this run's failed videos to stdout as one 'PPE failed: {...}' line when the pipeline
    serialises its summary. work/summary.json is shared by concurrent chunk runs, so the log is
    the reliable per-run record."""
    def __getattr__(self, name):
        return getattr(json, name)

    def dumps(self, obj, *a, **k):
        if isinstance(obj, dict) and "videos" in obj and "num_shards" in obj:
            failed = {i: r.get("errors", []) for i, r in obj["videos"].items() if r.get("status") == "failed"}
            print("PPE failed: " + json.dumps(failed), flush=True)
        return json.dumps(obj, *a, **k)


pipeline.json = _JsonShim()


def adopt_finished_discovery(argv: list[str]) -> None:
    """Resume support. The original pipeline writes source_done markers only after Qwen discovery
    has finished for the whole shard, and on a rerun it clears and redoes every video without a
    marker. So an interrupted discovery (crash, kill, NAS glitch) used to throw away all of its
    finished per-video results. Here, before the pipeline starts, write the marker for every video
    whose discovery output is already valid. That is exactly what the pipeline itself would write
    after discovery, so those videos are kept and only the rest are redone."""
    ap = argparse.ArgumentParser(add_help=False)
    for a in ("--tsv", "--video-root", "--output-root"):
        ap.add_argument(a, type=Path)
    for a, d in (("--shard-index", 0), ("--num-shards", 1), ("--limit", 0)):
        ap.add_argument(a, type=int, default=d)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a, _ = ap.parse_known_args(argv)
    if a.force or a.dry_run or a.tsv is None:
        return
    tsv = a.tsv.expanduser().resolve()
    videos = pipeline.parse_videos(tsv, a.video_root.expanduser().resolve(), a.shard_index, a.num_shards, a.limit)
    work = a.output_root.expanduser().resolve() / "work" / tsv.stem / f"shard_{a.shard_index:04d}"
    n = 0
    for video_id, video in videos:
        marker = work / "source_done" / f"{video_id}.json"
        if (video.is_file() and not pipeline.source_ready(marker, video)
                and pipeline.moving_map(work / "moving" / video_id / "physics_moving.json", video) is not None):
            pipeline.write_source_marker(marker, video)
            n += 1
    print(f"[ppe_fast] adopted {n} finished discovery results from an earlier run", flush=True)


if __name__ == "__main__":
    adopt_finished_discovery(sys.argv[1:])
    rc = pipeline.main(sys.argv[1:])
    print(f"[ppe_fast] velocity prompts={stats['prompts']} reconstructions={stats['reconstructions']} "
          f"seconds={stats['seconds']:.1f}", flush=True)
    raise SystemExit(rc)
