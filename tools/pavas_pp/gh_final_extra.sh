#!/usr/bin/env bash
# Extra runs for the final MMAudio vs PAVAS vs PAVAS++ table (run inside tmux on the node; at most 2 GPUs):
#   GPU A: train PAVAS in the paper's setting (phys_lr_mult=1; zero-init fix kept) -> run gh_pavas_lr1
#   GPU B (meanwhile): seeds 1, 2 of the main label-free rows (PAVAS-ft lr10, PAVAS++ gh_m3s_v_nolab);
#          MMAudio-ft seeds s1/s2_gh_b1cap already exist.
#   then GPUs A, B: gh_pavas_lr1 test generation (seed 0, 1, 2 + 6 caption swaps).
#   GH_ROOT=/dev/shm/shangjung/gh/pp GPU_A=0 GPU_B=4 bash gh_final_extra.sh
set -u
GH_ROOT=${GH_ROOT:?}; GA=${GPU_A:-0}; GB=${GPU_B:-4}
T=/tmp/shangjung; C=$T/code_gh/tools/pavas_pp; RUNROOT=${RUNROOT:-/dev/shm/shangjung}
export PATH=$T/envs/pavas/bin:$PATH HF_HUB_CACHE=$T/hf_cache/hub MMAUDIO_ROOT=$T/MMAudio
log(){ echo "[$(date '+%F %T')] $*"; }
Q=$T/evalq_extra; mkdir -p $Q $T/pavas_logs
W10=$RUNROOT/runs/gh_pavas/gh_pavas_ema_final.pth
WS=$T/runs/gh_m3s/gh_m3s_ema_final.pth
W1=$RUNROOT/runs/gh_pavas_lr1/gh_pavas_lr1_ema_final.pth
SOFT="object_cond.event.enable=true +data.ExtractedVGG_test.object_cond.contact_prob_npz=$T/gh/pp/contact_soft/probs.npz data.ExtractedVGG_test.object_cond.events_json=$T/gh/pp/contact_soft/gh-test-events-pred-caption.json"
for f in $W10 $WS $T/gh/pp/contact_soft/probs.npz $T/gh/pp/contact_soft/gh-test-events-pred-caption.json; do
  [ -e $f ] || { log "MISSING $f"; exit 1; }; done
for s in 1 2; do echo "s${s}_gh_pavas_ft|$W10|seed=$s"; done > $T/gh_jobs_extra_pavas10.txt
for s in 1 2; do echo "s${s}_gh_m3s_v_nolab|$WS|seed=$s $SOFT"; done > $T/gh_jobs_extra_m3s.txt
{ echo "gh_pavas_lr1_ft|$W1|"
  for s in 1 2; do echo "s${s}_gh_pavas_lr1_ft|$W1|seed=$s"; done
  for m in metal wood cloth rock leaf water; do echo "gh_pavas_lr1_ft_txt_$m|$W1|gh_text=-txt-$m"; done; } > $T/gh_jobs_extra_pavas1.txt

q(){ # gpu jobs cfg root
  EVAL_HOME=/dev/shm/shangjung/home GPU=$1 JOBS=$2 Q=$Q CFG=$3 GH_ROOT=$4 bash $C/gh_eval_queue.sh >> $T/pavas_logs/evqx_$1.log 2>&1; }

log "seed jobs on GPU $GB (background)"
( q $GB $T/gh_jobs_extra_pavas10.txt eval/gh_pavas_ft $GH_ROOT; q $GB $T/gh_jobs_extra_m3s.txt eval/gh_event $T/gh/pp; log "seed jobs finished" ) &
SP=$!

log "training gh_pavas_lr1 (GPU $GA, phys_lr_mult=1)"
cd $T
if [ ! -f $W1 ]; then
  TRAIN_ROOT=$RUNROOT CODE=$T/code_gh WEIGHTS=$T/weights/mmaudio_small_16k.pth GH_ROOT=$GH_ROOT NUM_WORKERS=${NUM_WORKERS:-16} \
  EVAL_HOME=/dev/shm/shangjung/home PAVAS_OBJ_CACHE=$RUNROOT/objcache_gh RUN_NAME=gh_pavas_lr1 CONFIG=train/gh_pavas GPUS=$GA \
    bash $C/gh_train.sh phys_lr_mult=1.0 > $RUNROOT/pavas_logs_gh_pavas_lr1.out 2>&1
  log "training exit: $(tail -1 $RUNROOT/pavas_logs_gh_pavas_lr1.out)"
fi
[ -f $W1 ] || { log "NO WEIGHTS $W1"; wait $SP; exit 1; }

log "gh_pavas_lr1 generation on GPU $GA (+ GPU $GB once the seed jobs finish)"
q $GA $T/gh_jobs_extra_pavas1.txt eval/gh_pavas_ft $GH_ROOT &
A=$!
wait $SP
q $GB $T/gh_jobs_extra_pavas1.txt eval/gh_pavas_ft $GH_ROOT
wait $A
log "done markers: $(ls $Q/done | wc -l)/13"
log "EXTRA_DONE"
