#!/usr/bin/env bash
# Evaluation queue: GPU workers share a job list; each job is claimed with mkdir on the NAS.
#   GPU=<id> JOBS=/project/shangjung/pavas_pp/eval_jobs.txt bash eval_queue.sh
# Job file: one job per line, "<name> <config> <weights> [hydra overrides...]"; '#' starts a comment.
# Each job runs eval_test.sh (generation + av-benchmark); done markers in $Q/done, logs in $Q/logs.
set -u
PP=/project/shangjung/pavas_pp
JOBS=${JOBS:-$PP/eval_jobs.txt}
# QDIR: queue state (claims/done/logs/tries); node-local when all workers share one node and the NAS
# refuses new files (it intermittently does).
Q=${QDIR:-$PP/evalq}; mkdir -p $Q/claims $Q/done $Q/logs $Q/tries
ME="$(hostname -s):gpu${GPU:?set GPU}"
log(){ echo "[$(date '+%F %T')] [$ME] eval_queue: $*" | tee -a $Q/queue.log >> $PP/logs/status.log; }
log "worker start ($JOBS)"
while true; do
  picked=0; waiting=0
  while read -r name config weights rest; do
    [ -z "${name:-}" ] && continue; [ "${name:0:1}" = "#" ] && continue
    [ -f $Q/done/$name ] && continue
    [ "$(cat $Q/tries/$name 2>/dev/null || echo 0)" -ge 2 ] && continue   # failed twice: leave it
    [ -f "$weights" ] || { waiting=1; continue; }                   # not trained yet: wait for it
    case $config in eval/gh_*) [ -f /project/data/greatest_hits/pavaspp/done/avbench ] || { waiting=1; continue; } ;; esac   # GH inputs not ready
    mkdir $Q/claims/$name 2>/dev/null || continue
    picked=1
    log "$name: start ($config $rest)"
    if GPU=$GPU NAME=$name WEIGHTS=$weights CONFIG=$config bash ${EVAL_TEST:-$PP/eval_test.sh} $rest < /dev/null > $Q/logs/$name.log 2>&1 \
       && grep -q "Test metrics" $Q/logs/$name.log; then
      touch $Q/done/$name; log "$name: DONE"
    else
      echo $(( $(cat $Q/tries/$name 2>/dev/null || echo 0) + 1 )) > $Q/tries/$name
      log "$name: FAILED try $(cat $Q/tries/$name) (log $Q/logs/$name.log)"; rm -rf $Q/claims/$name; sleep 60
    fi
    break   # re-read the job file after every job (jobs may be appended while workers run)
  done < $JOBS
  if [ $picked = 0 ]; then
    [ $waiting = 0 ] && { log "no unclaimed jobs left; worker end"; exit 0; }
    sleep 300   # some jobs still wait for weights / GH inputs
  fi
done
