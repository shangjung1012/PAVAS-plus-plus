#!/usr/bin/env bash
# av-benchmark ground-truth caches for subset_impact20 val/test (needed by training-time eval and evaluate.py).
#   GPU=<id> bash make_gt_cache.sh
# GT audio = first 8 s of each clip (44.1 kHz, padded/trimmed to exactly 352800 samples; some clips are 7.98 s), mono wav named <id>.wav (predictions are saved as <id>.flac).
# Audio features via av_bench.extract, video features (ImageBind + Synchformer) via av-benchmark's
# extract_video.py, both into $VGG/av_benchmark_cache/vggsound-<split>. Built locally, then copied.
set -u
source /home_nfs/shangjung/env.sh >/dev/null 2>&1
conda activate pavas
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} OMP_NUM_THREADS=4
VGG=/project/data/vggsound
AVB=/project/shangjung/av-benchmark       # cwd: ImageBind stores its checkpoint in ./.checkpoints
W=/tmp/shangjung/gt
cd $AVB
for split in val test; do
  out=$VGG/av_benchmark_cache/vggsound-$split
  [ -f $out/DONE ] && { echo "skip $split"; continue; }
  rm -rf $W/$split; mkdir -p $W/$split/audio $W/$split/video $W/$split/cache
  tail -n +2 $VGG/subset_impact20/vgg-$split.tsv | cut -f1 > $W/$split/ids.txt
  n=$(wc -l < $W/$split/ids.txt)
  echo "[$(date '+%F %T')] $split: $n clips, extracting GT audio"
  while read -r id; do
    ffmpeg -nostdin -loglevel error -y -i "$VGG/video/$id.mp4" -vn -ac 1 -af "aresample=44100,apad=whole_len=352800,atrim=end_sample=352800" -c:a pcm_s16le "$W/$split/audio/$id.wav" || echo "ffmpeg failed: $id"
    ln -sf "$VGG/video/$id.mp4" "$W/$split/video/$id.mp4"
  done < $W/$split/ids.txt
  echo "[$(date '+%F %T')] $split: audio features"
  python -c "
from pathlib import Path
from av_bench.extract import extract
extract(audio_path=Path('$W/$split/audio'), output_path=Path('$W/$split/cache'), device='cuda', batch_size=32, num_workers=8, audio_length=8.0)
" || { echo "audio extract failed"; exit 1; }
  echo "[$(date '+%F %T')] $split: video features"
  python extract_video.py --gt_cache $W/$split/cache --video_path $W/$split/video --gt_batch_size 1 --audio_length 8 \
    || { echo "video extract failed"; exit 1; }
  python - "$W/$split/cache" "$n" <<'EOF' || { echo "verify failed"; exit 1; }
import sys, torch
from pathlib import Path
d, n = Path(sys.argv[1]), int(sys.argv[2])
ok = True
for f in sorted(d.glob("*.pth")):
    k = len(torch.load(f, weights_only=True))
    good = k == n
    ok &= good
    print(f"  {f.name:28s} {k}/{n} {'OK' if good else 'BAD'}")
need = {"pann_features.pth", "vggish_features.pth", "passt_features_embed.pth", "passt_logits.pth",
        "imagebind_audio.pth", "synchformer_audio.pth", "imagebind_video.pth", "synchformer_video.pth"}
miss = need - {f.name for f in d.glob("*.pth")}
print("  missing files:", sorted(miss) or "none")
sys.exit(0 if ok and not miss else 1)
EOF
  mkdir -p $out && cp $W/$split/cache/*.pth $out/ && sync && cmp -s <(cd $W/$split/cache && ls -l *.pth | awk '{print $5,$9}') <(cd $out && ls -l *.pth | awk '{print $5,$9}') \
    && touch $out/DONE && echo "[$(date '+%F %T')] $split: DONE -> $out" || { echo "copy to NAS failed"; exit 1; }
done
echo "=== GT CACHE DONE ==="
