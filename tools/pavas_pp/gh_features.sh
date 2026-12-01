#!/usr/bin/env bash
# Greatest Hits test clips (gh_prepare.py output): every input PAVAS/PAVAS++ inference needs.
#   GPU=<id> bash gh_features.sh
# Steps (each skipped when its DONE marker exists), all under $G=/project/data/greatest_hits/pavaspp:
#   mmaudio_cache/vgg-gh-test   MMAudio 16k features (CLIP / Synchformer / text, GT latents)
#   clip_patches/gh-test        CLIP ViT-B/16 patch features
#   ppe/                        PPE (mass, segmentation, velocity) via ppe_fast.py, one shard
#   gt_audio/<id>.wav           first 8 s, mono 44.1 kHz (onset-metric reference)
#   av_benchmark_cache/gh-test  av-benchmark GT features (FD / IB / DeSync)
set -u
source /home_nfs/shangjung/env.sh >/dev/null 2>&1
conda activate pavas
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
PP=/project/shangjung/pavas_pp
G=/project/data/greatest_hits/pavaspp
TSV=$G/gh-test.tsv
L=/tmp/shangjung/pavas_logs; mkdir -p $L $G/done
log(){ echo "[$(date '+%F %T')] [$(hostname -s):gpu$GPU] gh_features: $*" | tee -a $PP/logs/status.log; }
step(){ local n=$1; shift; [ -f $G/done/$n ] && { log "$n: already done"; return 0; }
  log "$n: start"; if "$@" > $L/gh_$n.log 2>&1; then touch $G/done/$n; log "$n: OK"; else log "$n: FAILED (log $L/gh_$n.log)"; return 1; fi; }

cd /project/shangjung/PAVAS
step mmaudio torchrun --standalone --nproc_per_node=1 $PP/extract_mmaudio_cache.py --split gh-test --tsv $TSV \
  --video_root $G/video --mode 16k --batch_size 8 --num_workers 8 \
  --latent_dir /tmp/shangjung/gh_latents --output_dir $G/mmaudio_cache || exit 1
step clip python $PP/clip_extract_spawn.py --video_root $G/video --tsv $TSV --output_dir $G/clip_patches/gh-test \
  --clip_model vit_b_16 --clip_size 224 --batch_size 8 --num_workers 8 --direct_memmap || exit 1
step ppe python $PP/ppe_fast.py --tsv $TSV --video-root $G/video --output-root $G/ppe --num-shards 1 --shard-index 0 || true

gt_audio(){ mkdir -p $G/gt_audio
  tail -n +2 $TSV | cut -f1 | while read -r id; do
    ffmpeg -nostdin -loglevel error -y -i $G/video/$id.mp4 -vn -ac 1 \
      -af "aresample=44100,apad=whole_len=352800,atrim=end_sample=352800" -c:a pcm_s16le $G/gt_audio/$id.wav || return 1
  done; }
step gt_audio gt_audio || exit 1

avb(){ local W=/tmp/shangjung/gh_gt; rm -rf $W; mkdir -p $W/video $W/cache
  tail -n +2 $TSV | cut -f1 | while read -r id; do ln -sf $G/video/$id.mp4 $W/video/$id.mp4; done
  cd /project/shangjung/av-benchmark || return 1
  python -c "
from pathlib import Path
from av_bench.extract import extract
extract(audio_path=Path('$G/gt_audio'), output_path=Path('$W/cache'), device='cuda', batch_size=16, num_workers=8, audio_length=8.0)
" || return 1
  python extract_video.py --gt_cache $W/cache --video_path $W/video --gt_batch_size 1 --audio_length 8 || return 1
  mkdir -p $G/av_benchmark_cache/gh-test && cp $W/cache/*.pth $G/av_benchmark_cache/gh-test/ && sync; }
step avbench avb || exit 1
log "ALL DONE ($(ls $G/done | tr '\n' ' '))"
