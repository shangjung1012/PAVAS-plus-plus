#!/usr/bin/env bash
# Greatest Hits train / val clips (gh_prepare.py --split all): MMAudio 16k features for fine-tuning,
# plus the val references for the in-training evaluation. Everything node-local.
#   G=/tmp/shangjung/gh/pp CODE=/tmp/shangjung/code_gh GPUS=0,1 bash gh_train_features.sh
# Steps (skipped when $G/done/<step> exists):
#   mm_val / mm_train   $G/mmaudio_cache/vgg-gh-{val,train}{.tsv,/}   (train audio peak-normalised, as MMAudio does)
#   gt_val              $G/gt_audio_val/<id>.wav   (8 s mono 44.1 kHz)
#   avb_val             $G/av_benchmark_cache/gh-val
set -u
export PATH=/home_nfs/shangjung/conda/envs/pavas/bin:$PATH
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 HF_HUB_CACHE=/project3/shangjung/hf_cache/hub NUMBA_CACHE_DIR=/tmp/shangjung/numba_cache
G=${G:-/tmp/shangjung/gh/pp}; CODE=${CODE:-/tmp/shangjung/code_gh}; GPUS=${GPUS:-0,1}
PP=$CODE/tools/pavas_pp
NG=$(echo $GPUS | tr , '\n' | wc -l); G0=${GPUS%%,*}
L=/tmp/shangjung/pavas_logs/gh_train; mkdir -p $L $G/done
log(){ echo "[$(date '+%F %T')] gh_train_features: $*"; }
step(){ local n=$1; shift; [ -f $G/done/$n ] && { log "$n: already done"; return 0; }
  log "$n: start"; if "$@" > $L/$n.log 2>&1; then touch $G/done/$n; log "$n: OK"; else log "$n: FAILED (log $L/$n.log)"; return 1; fi; }

mm(){ local split=$1 norm=$2 gpus=$3 n=$4
  rm -rf /tmp/shangjung/gh_latents/gh-$split
  CUDA_VISIBLE_DEVICES=$gpus torchrun --standalone --nproc_per_node=$n $PP/extract_mmaudio_cache.py --split gh-$split \
    --tsv $G/gh-$split.tsv --video_root $G/video --mode 16k --batch_size 8 --num_workers 8 --normalize_audio $norm \
    --latent_dir /tmp/shangjung/gh_latents --output_dir $G/mmaudio_cache; }
cd /project/shangjung/PAVAS
step mm_val mm val false $G0 1 || exit 1
step mm_train mm train true $GPUS $NG || exit 1

gt_val(){ mkdir -p $G/gt_audio_val
  tail -n +2 $G/gh-val.tsv | cut -f1 | while read -r id; do
    ffmpeg -nostdin -loglevel error -y -i $G/video/$id.mp4 -vn -ac 1 \
      -af "aresample=44100,apad=whole_len=352800,atrim=end_sample=352800" -c:a pcm_s16le $G/gt_audio_val/$id.wav || return 1
  done; }
step gt_val gt_val || exit 1

avb_val(){ local W=/tmp/shangjung/gh_gt_val; rm -rf $W; mkdir -p $W/video $W/cache
  tail -n +2 $G/gh-val.tsv | cut -f1 | while read -r id; do ln -sf $G/video/$id.mp4 $W/video/$id.mp4; done
  cd /project/shangjung/av-benchmark || return 1
  CUDA_VISIBLE_DEVICES=$G0 python -c "
from pathlib import Path
from av_bench.extract import extract
extract(audio_path=Path('$G/gt_audio_val'), output_path=Path('$W/cache'), device='cuda', batch_size=16, num_workers=8, audio_length=8.0)
" || return 1
  CUDA_VISIBLE_DEVICES=$G0 python extract_video.py --gt_cache $W/cache --video_path $W/video --gt_batch_size 1 --audio_length 8 || return 1
  mkdir -p $G/av_benchmark_cache/gh-val && cp $W/cache/*.pth $G/av_benchmark_cache/gh-val/; }
step avb_val avb_val || exit 1
log "ALL DONE ($(ls $G/done | tr '\n' ' '))"
