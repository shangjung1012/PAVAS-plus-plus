#!/usr/bin/env bash
# PhyAV-Sound pairs (scratchpad phyav/prep): every input PAVAS/PAVAS++ inference needs, on gpu5 local disk.
#   GPU=<id> STEPS="mmaudio clip gt_audio avbench" bash phyav_feat.sh      (PPE: STEPS=ppe SHARDS=4 SHARD=k)
set -u
source /home_nfs/shangjung/env.sh >/dev/null 2>&1
conda activate pavas
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export NUMBA_CACHE_DIR=/tmp/shangjung/numba_cache MPLCONFIGDIR=/tmp/shangjung/mpl; mkdir -p $NUMBA_CACHE_DIR
PP=/project/shangjung/pavas_pp
G=/tmp/shangjung/phyav
TSV=$G/pa-test.tsv
L=$G/logs; mkdir -p $L $G/done
log(){ echo "[$(date '+%F %T')] [$(hostname -s):gpu$GPU] phyav: $*" | tee -a $G/status.log; }
step(){ local n=$1; shift; [ -f $G/done/$n ] && { log "$n: already done"; return 0; }
  log "$n: start"; if "$@" > $L/$n.log 2>&1; then touch $G/done/$n; log "$n: OK"; else log "$n: FAILED (log $L/$n.log)"; return 1; fi; }
cd /project/shangjung/PAVAS
for s in ${STEPS:?}; do case $s in
mmaudio) step mmaudio torchrun --standalone --nproc_per_node=1 $PP/extract_mmaudio_cache.py --split pa-test --tsv $TSV \
  --video_root $G/video --mode 16k --batch_size 8 --num_workers 8 \
  --latent_dir /tmp/shangjung/pa_latents --output_dir $G/mmaudio_cache || exit 1 ;;
clip) step clip python $PP/clip_extract_spawn.py --video_root $G/video --tsv $TSV --output_dir $G/clip_patches/pa-test \
  --clip_model vit_b_16 --clip_size 224 --batch_size 8 --num_workers 8 --direct_memmap || exit 1 ;;
ppe) step ppe_${SHARD:?} python $PP/ppe_fast.py --tsv $TSV --video-root $G/video --output-root $G/ppe \
  --num-shards ${SHARDS:?} --shard-index $SHARD || true ;;
gt_audio) gta(){ mkdir -p $G/gt_audio
  tail -n +2 $TSV | cut -f1 | while read -r id; do
    ffmpeg -nostdin -loglevel error -y -i $G/video/$id.mp4 -vn -ac 1 \
      -af "aresample=44100,apad=whole_len=352800,atrim=end_sample=352800" -c:a pcm_s16le $G/gt_audio/$id.wav || return 1
  done; }; step gt_audio gta || exit 1 ;;
avbench) avb(){ local W=/tmp/shangjung/pa_gt; rm -rf $W; mkdir -p $W/video $W/cache
  tail -n +2 $TSV | cut -f1 | while read -r id; do ln -sf $G/video/$id.mp4 $W/video/$id.mp4; done
  cd /project/shangjung/av-benchmark || return 1
  python -c "
from pathlib import Path
from av_bench.extract import extract
extract(audio_path=Path('$G/gt_audio'), output_path=Path('$W/cache'), device='cuda', batch_size=16, num_workers=8, audio_length=8.0)
" || return 1
  python extract_video.py --gt_cache $W/cache --video_path $W/video --gt_batch_size 1 --audio_length 8 || return 1
  mkdir -p $G/av_benchmark_cache/pa-test && cp $W/cache/*.pth $G/av_benchmark_cache/pa-test/; }; step avbench avb || exit 1 ;;
esac; done
log "steps '$STEPS' finished ($(ls $G/done | tr '\n' ' '))"
