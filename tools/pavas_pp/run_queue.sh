#!/usr/bin/env bash
# One GPU worker for subset_impact20 precompute.
#   GPU=<id> TASKS="features ppe0 ppe1" bash run_queue.sh
# Tasks: features (MMAudio cache + CLIP patches), ppe0 / ppe1 (PPE shard 0/1 of 2, val -> test -> train).
# Each task is claimed atomically (mkdir on the NAS), so several workers can share one task list
# without running the same task twice. Every step is verified, retried up to 3 times (10 min apart,
# to ride out NAS glitches), and resumable. Step logs go to node-local disk; status to the NAS.
set -u
source /home_nfs/shangjung/env.sh >/dev/null 2>&1
conda activate pavas
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1   # unbuffered: the stall watchdog watches log mtime
TASKS=${TASKS:-"features ppe0 ppe1"}
SHARDS=2
PP=/project/shangjung/pavas_pp
VGG=/project/data/vggsound
SUB=$VGG/subset_impact20
L=/tmp/shangjung/pavas_logs          # node-local logs
LOCAL=/tmp/shangjung/features        # node-local latents
# CLIP train patches (~183 GB) are written to node-local NVMe (NAS writes of that size hit ENOSPC);
# they are needed locally for training anyway. A NAS copy is made separately (sync_clip_train.sh).
LOCALFEAT=/tmp/shangjung/vggsound
TRIES=3; WAIT=600
ME="$(hostname -s):gpu$GPU"
mkdir -p $L $LOCAL
mkdir -p $PP/done $PP/claims $PP/logs $VGG/mmaudio_cache $VGG/clip_patches $VGG/ppe 2>/dev/null
log() {
  local m="[$(date '+%F %T')] [$ME] $*"
  echo "$m" | tee -a $L/queue_gpu$GPU.log
  echo "$m" >> $PP/logs/status.log 2>/dev/null || true
}
done_() { [ -f $PP/done/$1 ]; }
STALL=${STALL:-2700}   # kill a step whose log has not changed for 45 min (hung process)
# run_watched <log> <cmd...>: run cmd (own process group) with stdout/stderr -> log; kill on stall.
run_watched() {
  local lg=$1; shift
  setsid "$@" > $lg 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    local age=$(( $(date +%s) - $(stat -c %Y $lg 2>/dev/null || date +%s) ))
    if [ $age -gt $STALL ]; then
      log "STALL: no log output for ${age}s in $lg, killing pid $pid"
      kill -TERM -- -$pid 2>/dev/null; sleep 30; kill -KILL -- -$pid 2>/dev/null
    fi
  done
  wait $pid
}
mark() { touch $PP/done/$1 2>/dev/null || { sleep 60; touch $PP/done/$1; }; }
# The NAS intermittently rejects every data write with ENOSPC (all nodes, df shows free space).
nas_ok() { local f=$VGG/ppe/work/.probe_$(hostname -s)_$GPU
  head -c 4M /dev/urandom > $f 2>/dev/null && sync && rm -f $f; local r=$?; rm -f $f 2>/dev/null; return $r; }
nas_wait() { local n=0; until nas_ok; do [ $n = 0 ] && echo "[$(date '+%F %T')] NAS rejecting writes, waiting" >> $L/queue_gpu$GPU.log
  n=$((n+1)); sleep 300; done; [ $n -gt 0 ] && log "NAS writable again after ~$((n*5)) min"; return 0; }
cd /project/shangjung/PAVAS

# ---------- features ----------
mmaudio_ok() { sync; python $PP/verify_features.py mmaudio $SUB/vgg-$1.tsv $VGG/mmaudio_cache $1 $L/mmaudio_$1.log >> $L/verify.log 2>&1; }
clip_dir() { if [ $1 = train ]; then echo $LOCALFEAT/clip_patches/$1; else echo $VGG/clip_patches/$1; fi; }
clip_ok() { sync; ! grep -q "Error processing batch" $L/clip_$1.log 2>/dev/null &&
  python $PP/verify_features.py clip $SUB/vgg-$1.tsv $(clip_dir $1) >> $L/verify.log 2>&1; }

mmaudio_step() {
  local split=$1
  done_ mmaudio_$split && return 0
  if [ -f $VGG/mmaudio_cache/vgg-$split/meta.json ] && mmaudio_ok $split; then
    mark mmaudio_$split; log "mmaudio $split: already complete, verified"; return 0; fi
  for t in $(seq $TRIES); do
    log "mmaudio $split: extracting (try $t)"
    rm -rf $LOCAL/latents/$split
    run_watched $L/mmaudio_$split.log torchrun --standalone --nproc_per_node=1 $PP/extract_mmaudio_cache.py \
      --split $split --tsv $SUB/vgg-$split.tsv --video_root $VGG/video --mode 16k \
      --batch_size 8 --num_workers 8 \
      --latent_dir $LOCAL/latents/$split --output_dir $VGG/mmaudio_cache
    rc=$?
    if [ $rc = 0 ] && mmaudio_ok $split; then
      mark mmaudio_$split; rm -rf $LOCAL/latents/$split; log "mmaudio $split: OK $(grep "^\[mmaudio $split\]" $L/verify.log | tail -1)"; return 0; fi
    log "mmaudio $split: FAILED try $t (rc=$rc), log $L/mmaudio_$split.log"; [ $t -lt $TRIES ] && sleep $WAIT
  done
  return 1
}

clip_step() {
  local split=$1
  done_ clip_$split && return 0
  for t in $(seq $TRIES); do
    log "clip $split: extracting (try $t)"
    run_watched $L/clip_$split.log python $PP/clip_extract_spawn.py \
      --video_root $VGG/video --tsv $SUB/vgg-$split.tsv --output_dir $(clip_dir $split) \
      --clip_model vit_b_16 --clip_size 224 --batch_size 8 --num_workers 8 --direct_memmap
    rc=$?
    if [ $rc = 0 ] && clip_ok $split; then
      mark clip_$split; echo "$(hostname -s):$(clip_dir $split)" > $PP/done/clip_$split 2>/dev/null
      log "clip $split: OK ($(hostname -s):$(clip_dir $split))"; return 0; fi
    log "clip $split: FAILED try $t (rc=$rc), log $L/clip_$split.log"; [ $t -lt $TRIES ] && sleep $WAIT
  done
  return 1
}

task_features() {
  local fail=0
  for s in train val test; do mmaudio_step $s || fail=1; done
  for s in val test train; do clip_step $s || fail=1; done
  return $fail
}

# ---------- PPE ----------
task_ppe() {
  local shard=$1 fail=0
  for split in val test train; do
    done_ ppe_${split}_shard$shard && continue
    local ok=0 prevsig="" sig t=1 nas=0
    while [ $t -le $TRIES ]; do
      nas_wait
      log "ppe $split shard $shard: start (try $t)"
      run_watched $L/ppe_${split}_shard$shard.log python $PP/ppe_fast.py --tsv $SUB/vgg-$split.tsv \
        --video-root $VGG/video --output-root $VGG/ppe --num-shards $SHARDS --shard-index $shard
      rc=$?
      summ=$(grep 'PPE summary' $L/ppe_${split}_shard$shard.log | tail -1)
      nfail=$(echo "$summ" | grep -o "'failed': [0-9]*" | grep -o '[0-9]*$')
      log "ppe $split shard $shard: rc=$rc $summ"
      if [ $rc = 0 ] && [ -n "$summ" ] && [ "${nfail:-1}" = 0 ]; then ok=1; break; fi
      # Killed by a NAS outage (not the data): wait for the NAS and rerun without using up a try.
      # Finished per-clip results are kept on rerun (ppe_fast adopts discovery; later stages are per clip).
      if [ -z "$summ" ] && grep -q "No space left on device" $L/ppe_${split}_shard$shard.log && [ $nas -lt 200 ]; then
        nas=$((nas+1)); log "ppe $split shard $shard: NAS ENOSPC crash ($nas), rerunning once the NAS is writable"
        sleep 60; continue; fi
      # Same segmentation-gap clips failing twice in a row = deterministic Florence2 gaps
      # (upstream PAVAS drops these clips too): accept and record them instead of retrying.
      sig=$(python $PP/ppe_failsig.py $VGG/ppe/work/vgg-$split/shard_$(printf %04d $shard)/summary.json)
      if [ -n "$summ" ] && [ "$sig" != OTHER ] && [ "$sig" = "$prevsig" ]; then
        echo "$sig" | tr , '\n' > $VGG/ppe/work/seg_gaps_${split}_shard$shard.txt
        log "ppe $split shard $shard: ${nfail} clips with deterministic segmentation gaps accepted (dropped): $sig"
        ok=1; break; fi
      prevsig=$sig
      [ $t -lt $TRIES ] && { [ "$sig" = OTHER ] && sleep $WAIT || sleep 60; }
      t=$((t+1))
    done
    if [ $ok = 1 ]; then mark ppe_${split}_shard$shard; log "ppe $split shard $shard: OK"
    else fail=1; log "ppe $split shard $shard: FAILED after $TRIES tries (rc=$rc, failed=${nfail:-?}) — continuing"; fi
  done
  return $fail
}

# ---------- queue ----------
log "=== worker start, tasks: $TASKS ==="
for task in $TASKS; do
  done_ task_$task && { log "$task: already done"; continue; }
  if ! mkdir $PP/claims/$task 2>/dev/null; then
    log "$task: claimed by $(cat $PP/claims/$task/owner 2>/dev/null), skipping"; continue; fi
  echo "$ME $(date '+%F %T')" > $PP/claims/$task/owner
  log "$task: start"
  case $task in
    features) task_features ;;
    ppe0) task_ppe 0 ;;
    ppe1) task_ppe 1 ;;
    *) log "unknown task $task"; false ;;
  esac
  rc=$?
  if [ $rc = 0 ]; then mark task_$task; log "$task: DONE"
  else rm -rf $PP/claims/$task; log "$task: FAILED (claim released; rerun to resume)"; fi
done
log "=== worker end ==="
