#!/usr/bin/env bash
# PAVAS baseline fine-tune on subset_impact20, on gpu3 with all data on node-local NVMe.
#   GPUS=0,1 bash train_pavas.sh [extra hydra overrides...]
#   PAVAS++: CODE=/project/shangjung/PAVAS-plus-plus CONFIG=train/pavaspp_impact20 RUN_NAME=pavaspp_impact20 GPUS=2 bash train_pavas.sh ...
# Run dir is local (/tmp/shangjung/runs/<run name>): the NAS intermittently rejects writes, which must
# not kill training. A background loop mirrors the run dir to /project/shangjung/runs/ every 10 min.
# NOTE: env.sh exports EXP (another project), so the run name variable is RUN_NAME, never EXP.
set -u
source /home_nfs/shangjung/env.sh >/dev/null 2>&1
conda activate pavas
# TRAIN_ROOT: node-local base for data, run dirs and logs (/dev/shm/shangjung on gpu7, whose disks are full).
# EVAL_HOME: alternative HOME holding the av-benchmark model caches (~/.cache) for the in-training evals.
TR=${TRAIN_ROOT:-/tmp/shangjung}
[ -n "${EVAL_HOME:-}" ] && export HOME=$EVAL_HOME
export PAVAS_OBJ_CACHE=${PAVAS_OBJ_CACHE:-$TR/objcache}   # per-clip object-condition cache (see extracted_vgg.py)
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1} OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # batch 64 on one 24 GB card is near the limit
# rank 0 runs av-benchmark alone at every eval (several minutes) while the other rank waits in the
# next all-reduce: the default 480 s NCCL heartbeat watchdog aborted a 2-GPU run there.
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200
NG=$(echo $CUDA_VISIBLE_DEVICES | tr , '\n' | wc -l)
NAME=${RUN_NAME:-pavas_impact20}
CODE=${CODE:-/project/shangjung/PAVAS}
CONFIG=${CONFIG:-train/pavas_impact20}
D=$TR/vggsound
RUN=$TR/runs/$NAME
L=$TR/pavas_logs/$NAME   # per run: several runs may share a node
mkdir -p $RUN $L /project/shangjung/runs
( while sleep 600; do timeout 300 rsync -a $RUN /project/shangjung/runs/ 2>/dev/null; done ) &
SYNC=$!
cd $CODE
# own session: survives a tmux/ssh hangup; its pgid is written for the switch watcher
setsid torchrun --standalone --nproc_per_node=$NG train.py --config-name $CONFIG \
  exp_id=$NAME weights=${WEIGHTS:-/project/shangjung/PAVAS/weights/mmaudio_small_16k.pth} \
  feat_root=$D ppe_root=$D/ppe gt_root=$D/av_benchmark_cache hydra.run.dir=$RUN \
  num_workers=${NUM_WORKERS:-8} "$@" &   # data loading is CPU-bound (~0.44 s/sample: npz masks + patch attention)
TP=$!
echo $TP > $L/train.pgid
trap "kill $SYNC 2>/dev/null; timeout 300 rsync -a $RUN /project/shangjung/runs/" EXIT
wait $TP
