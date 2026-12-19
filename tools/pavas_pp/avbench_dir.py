"""av-benchmark metrics (FD / KL / IB / DeSync ...) for any directory of generated audio against a GT cache,
the same computation evaluate.py runs after generation (runner.eval). For baselines that are not produced by
evaluate.py (retrieval, DSP edits, other models).

  python tools/pavas_pp/avbench_dir.py --gt_cache <gh_root>/av_benchmark_cache/gh-test \
      --dir name=<dir of .flac/.wav> [--dir ...] --out metrics.json
"""
import argparse
import json
from pathlib import Path

from av_bench.evaluate import evaluate
from av_bench.extract import extract

ap = argparse.ArgumentParser()
ap.add_argument('--gt_cache', required=True)
ap.add_argument('--dir', action='append', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--bs', type=int, default=8)
a = ap.parse_args()
res = json.load(open(a.out)) if Path(a.out).exists() else {}
for spec in a.dir:
    name, d = spec.split('=', 1)
    cache = Path(d) / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    extract(audio_path=Path(d), output_path=cache, device='cuda', batch_size=a.bs, audio_length=8.0)
    m = {k: float(v) for k, v in evaluate(gt_audio_cache=Path(a.gt_cache), pred_audio_cache=cache).items()}
    res[name] = m
    print(name, {k: round(m[k], 4) for k in ('FD-PASST', 'KL-PASST-softmax', 'IB-Score', 'DeSync') if k in m}, flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)
