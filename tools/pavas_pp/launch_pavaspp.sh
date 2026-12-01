#!/usr/bin/env bash
# Start the PAVAS++ training run on this node as soon as it is ready; several nodes may run this
# launcher, the first one to claim (mkdir on the NAS) wins and the others exit.
#   GPU_CANDIDATES="0 1 2 3" [READY_FILE=/tmp/shangjung/vggsound/.complete] [WAIT_PATTERN='...'] bash launch_pavaspp.sh
# READY_FILE: node-local data is complete. WAIT_PATTERN: wait for this line in status.log first
# (e.g. the baseline's "TRAINING DONE" on the node it occupies). Uses at most 2 GPUs.
PP=/project/shangjung/pavas_pp
ST=$PP/logs/status.log
CLAIM=$PP/claims/pavaspp_train
READY_FILE=${READY_FILE:-/tmp/shangjung/vggsound/.complete}
GPU_CANDIDATES=${GPU_CANDIDATES:-"0 1"}
MAXG=${MAXG:-2}   # GPUs to take (1 or 2)
log(){ echo "[$(date "+%F %T")] [$(hostname -s)] launcher(pavaspp): $*" | tee -a $ST; }
nfree(){ [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $1 | grep -c .)" = 0 ]; }
log "waiting (ready file $READY_FILE, GPUs $GPU_CANDIDATES${WAIT_PATTERN:+, pattern '$WAIT_PATTERN'})"
while true; do
  [ -d $CLAIM ] && { log "already claimed by $(cat $CLAIM/owner 2>/dev/null); exiting"; exit 0; }
  if [ -f $READY_FILE ] && { [ -z "${WAIT_PATTERN:-}" ] || grep -q "$WAIT_PATTERN" $ST; }; then
    free=(); for g in $GPU_CANDIDATES; do nfree $g && free+=($g); done
    if [ ${#free[@]} -gt 0 ]; then
      mkdir $CLAIM 2>/dev/null || continue
      echo "$(hostname -s) GPUs ${free[*]:0:$MAXG} $(date "+%F %T")" > $CLAIM/owner
      log "claimed; starting PAVAS++ on GPU pool '${free[*]:0:$MAXG}'"
      exec env RUN_NAME=pavaspp_impact20 CODE=/project/shangjung/PAVAS-plus-plus CONFIG=train/pavaspp_impact20 \
        GPU_POOL="${free[*]:0:$MAXG}" bash $PP/supervise_train.sh
    fi
  fi
  sleep 30
done
