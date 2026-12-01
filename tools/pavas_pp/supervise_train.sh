#!/usr/bin/env bash
# gpu3: keep PAVAS training alive until it finishes (run dir has <name>_ema_final.pth), and move it
# to 2 GPUs when possible.
# - dies (crash / memory guard) or stalls (rank0 log silent 45 min) -> restart on free GPU(s);
#   train.py resumes from ckpt_last (saved every 1000 it). Global batch stays 64 on 1 or 2 GPUs.
# - running on 1 GPU and the other GPU has been free for FREE_POLLS x 15 s (another user's short
#   back-to-back jobs leave brief gaps) and it < SWITCH_MAX -> stop and restart on GPU 0,1.
#   A switch attempt that ends up on 1 GPU again blocks further attempts for 30 min.
L=/tmp/shangjung/pavas_logs
RUN=/tmp/shangjung/runs/pavas_impact20
ST=/project/shangjung/pavas_pp/logs/status.log
MAXRESTART=${MAXRESTART:-6}; SWITCH_MAX=${SWITCH_MAX:-8000}; FREE_POLLS=${FREE_POLLS:-12}
ARGS="+val_num_workers=3 save_checkpoint_interval=1000"
log(){ echo "[$(date "+%F %T")] [gpu3] supervisor: $*" | tee -a $ST; }
pg(){ cat $L/train.pgid 2>/dev/null || echo 999999999; }
alive(){ kill -0 -- -$(pg) 2>/dev/null; }
nfree(){ [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $1 | grep -c .)" = 0 ]; }
curit(){ grep -ahoE "it +[0-9]+:" $(ls -t $RUN/train-*-rank0.log 2>/dev/null | head -1) 2>/dev/null | tail -1 | grep -oE "[0-9]+"; }
gpus(){ tr '\0' '\n' < /proc/$(pg)/environ 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p'; }
stop(){ local p=$(pg); kill -TERM -- -$p 2>/dev/null
  for i in $(seq 60); do kill -0 -- -$p 2>/dev/null || break; sleep 2; done
  kill -KILL -- -$p 2>/dev/null; tmux kill-session -t pavas_train 2>/dev/null; sleep 5; }
start(){ # start on both GPUs if free, else one; returns 1 if none free
  local G W
  if nfree 0 && nfree 1; then G=0,1 W=8; elif nfree 1; then G=1 W=14; elif nfree 0; then G=0 W=14; else return 1; fi
  mv $L/train_pavas.log $L/train_pavas.log.$(date +%m%d_%H%M%S) 2>/dev/null; rm -f $L/train.pgid
  tmux new-session -d -s pavas_train "env GPUS=$G NUM_WORKERS=$W bash /project/shangjung/pavas_pp/train_pavas.sh $ARGS > $L/train_pavas.log 2>&1"
  for i in $(seq 30); do [ -s $L/train.pgid ] && break; sleep 2; done
  log "started on GPU $G ($W train workers/GPU, pgid $(pg)); resumes from ckpt_last if present"; }
n=0; c=0; noswitch_until=0
log "watching training (pgid $(pg), GPU $(gpus))"
while true; do
  while alive; do
    f=$(ls -t $RUN/train-*-rank0.log 2>/dev/null | head -1)
    age=$(( $(date +%s) - $(stat -c %Y $f 2>/dev/null || date +%s) ))
    if [ $age -gt 2700 ]; then log "STALL: rank0 log silent ${age}s, killing pgid $(pg)"; stop; break; fi
    g=$(gpus)
    if [ -n "$g" ] && [ "${g/,/}" = "$g" ]; then          # on a single GPU
      o=$((1-g)); if nfree $o; then c=$((c+1)); else c=0; fi
      if [ $c -ge $FREE_POLLS ] && [ $(date +%s) -ge $noswitch_until ]; then
        c=0; it=$(curit); it=${it:-0}
        if [ $it -lt $SWITCH_MAX ]; then
          log "GPU $o free for $((FREE_POLLS*15))s, training at it $it: switching to 2 GPUs (resume from last 1000-it checkpoint)"
          stop; until start; do sleep 30; done
          [ "$(gpus)" = "0,1" ] || { noswitch_until=$(( $(date +%s) + 1800 )); log "switch got only GPU $(gpus); no new switch attempt for 30 min"; }
          continue
        fi
      fi
    fi
    sleep 15
  done
  sleep 5
  if ls $RUN/*_ema_final.pth >/dev/null 2>&1; then log "TRAINING DONE ($(ls $RUN/*_ema_final.pth))"; exit 0; fi
  n=$((n+1)); [ $n -gt $MAXRESTART ] && { log "training died $n times, giving up"; exit 1; }
  log "training died at it $(curit) (restart $n/$MAXRESTART): $(grep -av UserWarning $L/train_pavas.log | tail -2 | tr '\n' ' ' | cut -c1-300)"
  tmux kill-session -t pavas_train 2>/dev/null
  sleep 120
  until start; do sleep 30; done
done
