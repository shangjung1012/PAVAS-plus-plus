#!/usr/bin/env bash
# Fair PAVAS baseline on Greatest Hits, end to end on one node (run inside tmux; at most 2 GPUs):
# text-swap caches -> train/gh_pavas on GPU A -> test generation (original captions + 6 caption swaps) on GPUs A, B.
#   GH_ROOT=/dev/shm/shangjung/gh/pp GPU_A=0 GPU_B=1 bash gh_pavas_pipeline.sh
set -u
GH_ROOT=${GH_ROOT:?}; GA=${GPU_A:-0}; GB=${GPU_B:-1}
T=/tmp/shangjung; C=$T/code_gh/tools/pavas_pp; RUNROOT=${RUNROOT:-/dev/shm/shangjung}
export PATH=$T/envs/pavas/bin:$PATH HF_HUB_CACHE=$T/hf_cache/hub MMAUDIO_ROOT=$T/MMAudio
log(){ echo "[$(date '+%F %T')] $*"; }
for f in clip_patches/gh-train/vgg-patches/clip_patches.npy mmaudio_cache/vgg-gh-train/meta.json ppe/mass av_benchmark_cache/gh-val gh-train-events.json; do
  [ -e $GH_ROOT/$f ] || { log "MISSING $GH_ROOT/$f"; exit 1; }; done
log "text-swap caches (GPU $GB)"
cd $GH_ROOT/mmaudio_cache
for m in metal wood cloth rock leaf water; do
  [ -f vgg-gh-test-txt-$m/text_features.memmap ] || CUDA_VISIBLE_DEVICES=$GB python $C/gh_text_cache.py --caption "hitting $m with a stick" \
    --src vgg-gh-test --out vgg-gh-test-txt-$m --synchformer $T/ext_weights/synchformer_state_dict.pth 2>&1 | grep -E "wrote|Error"
done
log "training PAVAS (GPU $GA)"
cd $T
if [ ! -f $RUNROOT/runs/gh_pavas/gh_pavas_ema_final.pth ]; then
  TRAIN_ROOT=$RUNROOT CODE=$T/code_gh WEIGHTS=$T/weights/mmaudio_small_16k.pth GH_ROOT=$GH_ROOT NUM_WORKERS=${NUM_WORKERS:-16} \
  EVAL_HOME=/dev/shm/shangjung/home PAVAS_OBJ_CACHE=$RUNROOT/objcache_gh RUN_NAME=gh_pavas CONFIG=train/gh_pavas GPUS=$GA \
    bash $C/gh_train.sh > $RUNROOT/pavas_logs_gh_pavas.out 2>&1
  log "training exit: $(tail -1 $RUNROOT/pavas_logs_gh_pavas.out)"
fi
W=$RUNROOT/runs/gh_pavas/gh_pavas_ema_final.pth
[ -f $W ] || { log "NO WEIGHTS $W"; exit 1; }
{ echo "gh_pavas_ft|$W|"
  for m in metal wood cloth rock leaf water; do echo "gh_pavas_ft_txt_$m|$W|gh_text=-txt-$m"; done; } > $T/gh_jobs_pavas.txt
log "test generation (GPUs $GA, $GB)"
for g in $GA $GB; do
  tmux new-session -d -s pavas_evqp_$g "EVAL_HOME=/dev/shm/shangjung/home GPU=$g JOBS=$T/gh_jobs_pavas.txt Q=$T/evalq_pavas CFG=eval/gh_pavas_ft GH_ROOT=$GH_ROOT bash $C/gh_eval_queue.sh > $T/pavas_logs/evqp_$g.log 2>&1"
done
while tmux has-session -t pavas_evqp_$GA 2>/dev/null || tmux has-session -t pavas_evqp_$GB 2>/dev/null; do sleep 60; done
log "generation done: $(ls $T/evalq_pavas/done | wc -l)/7"
log "PIPELINE_DONE"
