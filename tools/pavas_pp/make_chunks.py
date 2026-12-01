"""Split the unfinished train PPE clips of both shards into chunks for chunk_worker.sh.
A clip is unfinished if it has moving objects but its segmentation or velocity is not complete.
Writes <out>/s<shard>_<nnn>.txt (one video id per line), interleaving the two shards.
Usage: make_chunks.py <out_dir> [chunk_size]"""
import sys
from pathlib import Path
sys.path.insert(0, "/project/shangjung/PAVAS/precompute/ppe/scripts")
import run_ppe_pipeline as P

R = Path("/project/data/vggsound/ppe")
TSV = Path("/project/data/vggsound/subset_impact20/vgg-train.tsv")
out = Path(sys.argv[1]); size = int(sys.argv[2]) if len(sys.argv) > 2 else 100
out.mkdir(parents=True, exist_ok=True)
per = {}
for s in (0, 1):
    W = R / "work/vgg-train" / f"shard_{s:04d}"
    todo = []
    for vid, v in P.parse_videos(TSV, Path("/project/data/vggsound/video"), s, 2, 0):
        objs = P.moving_map(W / "moving" / vid / "physics_moving.json", v)
        if not objs:
            continue
        frames = W / "frames" / vid
        n = len(list(frames.glob("*.jpg")))
        done = (n > 0 and P.segmentation_ready(R / "segmentation", vid, objs, n)
                and all(P.velocity_ready(R / "velocity" / vid / str(i) / "speeds" / "instant_speeds.csv", vid, i, n)
                        for i in range(len(objs))))
        if not done:
            todo.append(vid)
    per[s] = [todo[i:i + size] for i in range(0, len(todo), size)]
    print(f"shard {s}: {len(todo)} unfinished clips -> {len(per[s])} chunks", flush=True)
k = 0
for j in range(max(len(c) for c in per.values())):
    for s in (0, 1):
        if j < len(per[s]):
            (out / f"{k:03d}_s{s}.txt").write_text("\n".join(per[s][j]) + "\n")
            k += 1
print(f"{k} chunk files in {out}")
