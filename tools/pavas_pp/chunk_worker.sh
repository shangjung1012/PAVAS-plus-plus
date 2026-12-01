#!/usr/bin/env bash
# Chunked PPE worker for the train split (several per GPU / node allowed).
#   GPU=<id> SLOT=<a|b|...> bash chunk_worker.sh
# Claims chunk files from $PP/chunks (made by make_chunks.py) one at a time (mkdir claim on the NAS)
# and runs ppe_fast.py restricted to that chunk (PPE_INCLUDE). A chunk is done when every clip is
# complete or failed only with Florence2 segmentation gaps (deterministic, dropped as upstream does).
# Failed chunks are released and retried later (3 tries; NAS ENOSPC crashes do not count).
set -u
source /home_nfs/shangjung/env.sh >/dev/null 2>&1
conda activate pavas
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
SLOT=${SLOT:-a}
PP=/project/shangjung/pavas_pp
VGG=/project/data/vggsound
SUB=$VGG/subset_impact20
C=$PP/chunks
L=/tmp/shangjung/pavas_logs
STALL=${STALL:-2700}
ME="$(hostname -s):gpu$GPU$SLOT"
mkdir -p $L; mkdir -p $C/claims $C/done $C/tries 2>/dev/null
log() { local m="[$(date '+%F %T')] [$ME] $*"; echo "$m" >> $L/chunks_gpu$GPU$SLOT.log; echo "$m" >> $PP/logs/status.log 2>/dev/null || true; }
nas_ok() { local f=$VGG/ppe/work/.probe_$(hostname -s)_$GPU$SLOT
  head -c 4M /dev/urandom > $f 2>/dev/null && sync && rm -f $f; local r=$?; rm -f $f 2>/dev/null; return $r; }
nas_wait() { local n=0; until nas_ok; do n=$((n+1)); sleep 300; done; [ $n -gt 0 ] && log "NAS writable again after ~$((n*5)) min"; return 0; }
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
# all failures in this run's log are segmentation gaps -> prints their ids, else OTHER
seg_gaps_only() { python - "$1" <<'PY'
import json, sys
SEG = "Segmentation output missing or incomplete"
# progress bars (\r, no newline) can precede the marker on the same line
lines = [l[l.index("PPE failed: "):] for l in open(sys.argv[1], errors="replace") if "PPE failed: " in l]
if not lines: print("OTHER"); sys.exit()
bad = json.loads(lines[-1][len("PPE failed: "):])
print("OTHER" if any(e != [SEG] for e in bad.values()) else ",".join(sorted(bad)))
PY
}
cd /project/shangjung/PAVAS
log "chunk worker start"
nas=0
while :; do
  picked=""
  for f in $C/[0-9][0-9][0-9]_s[01].txt; do
    n=$(basename $f .txt)
    [ -e $C/done/$n ] && continue
    [ "$(cat $C/tries/$n 2>/dev/null || echo 0)" -ge 3 ] && continue
    mkdir $C/claims/$n 2>/dev/null || continue
    picked=$n; break
  done
  [ -z "$picked" ] && break
  n=$picked; s=${n##*_s}
  echo "$ME $(date '+%F %T')" > $C/claims/$n/owner
  nas_wait
  lg=$L/chunk_$n.log
  log "chunk $n (shard $s, $(wc -l < $C/$n.txt) clips): start"
  t0=$(date +%s)
  PPE_INCLUDE=$C/$n.txt run_watched $lg python $PP/ppe_fast.py --tsv $SUB/vgg-train.tsv \
    --video-root $VGG/video --output-root $VGG/ppe --num-shards 2 --shard-index $s
  rc=$?
  summ=$(grep 'PPE summary' $lg | tail -1 | sed 's/; details.*//')
  mins=$(( ($(date +%s) - t0) / 60 ))
  if [ -n "$summ" ]; then
    gaps=""; [ $rc = 0 ] || gaps=$(seg_gaps_only $lg)
    if [ $rc = 0 ] || [ "$gaps" != OTHER ]; then
      [ -n "$gaps" ] && { mkdir -p $C/gaps; echo "$gaps" | tr , '\n' > $C/gaps/done_gaps_$n.txt; }
      touch $C/done/$n; rm -rf $C/claims/$n
      log "chunk $n: OK in ${mins} min, $summ${gaps:+ (seg gaps dropped: $gaps)}"; continue
    fi
  fi
  rm -rf $C/claims/$n
  if [ -z "$summ" ] && grep -q "No space left on device" $lg && [ $nas -lt 200 ]; then
    nas=$((nas+1)); log "chunk $n: NAS ENOSPC crash after ${mins} min, released"; sleep 60; continue; fi
  k=$(( $(cat $C/tries/$n 2>/dev/null || echo 0) + 1 )); echo $k > $C/tries/$n
  log "chunk $n: FAILED try $k (rc=$rc) $summ, log $lg"; sleep 120
done
log "chunk worker end (no claimable chunks left)"
