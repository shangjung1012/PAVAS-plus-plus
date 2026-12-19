#!/usr/bin/env bash
# PAVAS PPE (mass / segmentation / velocity) for the Greatest Hits train + val clips, for the fair
# "PAVAS fine-tuned on GH" baseline. One process per call; run inside tmux on the node.
#   ROOT=/tmp/shangjung/gh GPU=0 SLOT=a SHARDS="0 1 2 3" [NSH=16] [VAL=1] bash gh_ppe_worker.sh
# The train tsv is split into NSH static shards (run_ppe_pipeline --num-shards); this worker runs the
# shards in SHARDS one after another, VAL=1 runs the val split first. Everything is node-local:
#   $ROOT/pp/video, $ROOT/pp/gh-{train,val}.tsv  ->  $ROOT/ppe/{mass,segmentation,velocity,work}
# A shard is done ($ROOT/ppe/done/<split>_<k>) when the pipeline exits 0 or all failures are Florence2
# segmentation gaps (deterministic, dropped as upstream does). Other failures are retried up to 3 times.
# DISC_TIMEOUT (default 60 s, upstream 12 s): per-video Qwen discovery timeout. On a shared GPU the VLM can be
# slowed down or partly offloaded to the CPU, and upstream's 12 s then skips clips (no physics for them, which
# would handicap PAVAS); the longer limit only removes those false skips.
set -u
PYENV=${PYENV:-$([ -x /tmp/shangjung/envs/pavas/bin/python ] && echo /tmp/shangjung/envs/pavas || echo /home_nfs/shangjung/conda/envs/pavas)}
export PATH=$PYENV/bin:$PATH
export HF_HUB_CACHE=/project3/shangjung/hf_cache/hub
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
ROOT=${ROOT:?set ROOT}; SLOT=${SLOT:-a}; NSH=${NSH:-16}
PP=/project/shangjung/pavas_pp
O=$ROOT/ppe; L=$ROOT/ppe_logs; mkdir -p $O/done $L
export NUMBA_CACHE_DIR=$ROOT/numba_cache
ME="$(hostname -s):gpu$GPU$SLOT"
log(){ echo "[$(date '+%F %T')] [$ME] $*" | tee -a $L/worker_gpu$GPU$SLOT.log; }
seg_gaps_only(){ python - "$1" <<'PY'
import json, sys
SEG = "Segmentation output missing or incomplete"
lines = [l[l.index("PPE failed: "):] for l in open(sys.argv[1], errors="replace") if "PPE failed: " in l]
if not lines: print("OTHER"); sys.exit()
bad = json.loads(lines[-1][len("PPE failed: "):])
print("OTHER" if any(e != [SEG] for e in bad.values()) else len(bad))
PY
}
one(){ local split=$1 nsh=$2 k=$3 name=$1_$3 lg=$L/$1_$3.log try
  [ -e $O/done/$name ] && { log "$name: already done"; return 0; }
  for try in 1 2 3; do
    log "$name: start (try $try)"; local t0=$(date +%s)
    python $PP/ppe_fast.py --tsv $ROOT/pp/gh-$split.tsv --video-root $ROOT/pp/video --output-root $O \
      --num-shards $nsh --shard-index $k --discovery-timeout ${DISC_TIMEOUT:-60} > $lg 2>&1
    local rc=$? summ=$(grep 'PPE summary' $lg | tail -1 | sed 's/; details.*//' | cut -c1-200) mins=$(( ($(date +%s) - t0) / 60 ))
    if [ -n "$summ" ]; then
      local gaps=0; [ $rc = 0 ] || gaps=$(seg_gaps_only $lg)
      if [ $rc = 0 ] || [ "$gaps" != OTHER ]; then
        touch $O/done/$name; log "$name: OK in ${mins} min, $summ (seg gaps dropped: $gaps)"; return 0; fi
    fi
    log "$name: FAILED try $try rc=$rc after ${mins} min: $summ (log $lg)"; sleep 120
  done
  return 1; }
cd /project/shangjung/PAVAS
log "worker start: shards '${SHARDS:-}' of $NSH, val=${VAL:-0}, python $(which python)"
[ "${VAL:-0}" = 1 ] && one val 1 0
for k in ${SHARDS:-}; do one train $NSH $k; done
log "worker end"
