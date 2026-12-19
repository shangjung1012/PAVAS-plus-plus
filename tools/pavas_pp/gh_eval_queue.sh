#!/usr/bin/env bash
# Generation queue for Greatest Hits test runs (run inside tmux on the node; several workers share one queue).
#   GPU=0 JOBS=/tmp/shangjung/gh_jobs.txt bash gh_eval_queue.sh
# Job line: name|weights.pth|hydra overrides (space-separated)     ('#' lines ignored)
# Output: /tmp/shangjung/eval/<name>/<name>/test-sampled/000000000/*.flac (+ av-benchmark metrics in the log);
# a job is claimed with mkdir $Q/claim/<name> and marked done with $Q/done/<name>.
set -u
TR=${TRAIN_ROOT:-/tmp/shangjung}
PYENV=${PYENV:-$([ -x $TR/envs/pavas/bin/python ] && echo $TR/envs/pavas || echo /home_nfs/shangjung/conda/envs/pavas)}
export PATH=$PYENV/bin:$PATH
export HF_HUB_CACHE=$([ -d $TR/hf_cache/hub/models--apple--DFN5B-CLIP-ViT-H-14-384 ] && echo $TR/hf_cache/hub || echo /project3/shangjung/hf_cache/hub)
export NUMBA_CACHE_DIR=$TR/numba_cache OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -n "${EVAL_HOME:-}" ] && export HOME=$EVAL_HOME
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU}
JOBS=${JOBS:?set JOBS}; Q=${Q:-$TR/evalq_gh}; CFG=${CFG:-eval/gh_event}; GH_ROOT=${GH_ROOT:-$TR/gh/pp}; mkdir -p $Q/claim $Q/done $TR/eval $TR/pavas_logs/eval
cd ${CODE:-$TR/code_gh}
log(){ echo "[$(date '+%F %T')] gpu$GPU $*"; }
while true; do
  picked=0
  while IFS='|' read -r name w ov; do
    [ -z "$name" ] || [ "${name:0:1}" = "#" ] && continue
    [ -e $Q/done/$name ] && continue
    mkdir $Q/claim/$name 2>/dev/null || continue
    picked=1
    if [ ! -f "$w" ]; then log "$name: weights missing $w"; rmdir $Q/claim/$name; sleep 30; continue; fi
    OUT=$TR/eval/$name; rm -rf $OUT
    log "$name: start"
    python -m torch.distributed.run --standalone --nproc_per_node=1 evaluate.py --config-name $CFG \
      exp_id=$name +test.weight_path=$w hydra.run.dir=$OUT +output_root=$OUT gh_root=$GH_ROOT $ov \
      > $TR/pavas_logs/eval/$name.log 2>&1
    rc=$?; n=$(find $OUT/$name/test-sampled -name "*.flac" 2>/dev/null | wc -l)
    if [ $rc = 0 ] && [ $n -ge 244 ]; then touch $Q/done/$name; log "$name: OK ($n clips)"
    else log "$name: FAILED rc=$rc n=$n (log $TR/pavas_logs/eval/$name.log)"; fi
  done < $JOBS
  [ $picked = 0 ] && { log "queue empty"; break; }
done
