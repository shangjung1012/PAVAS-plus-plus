#!/usr/bin/env bash
# Generate + evaluate (av-benchmark) a checkpoint on the subset_impact20 test split (982 clips).
#   GPU=<id> NAME=<eval name> WEIGHTS=<.pth> [CODE=...] [CONFIG=eval/pavas_impact20] bash eval_test.sh [hydra overrides]
# e.g. split guidance: ... bash eval_test.sh phys_cfg_strength=6.0
# Test features / PPE / GT caches are read from the NAS (small); outputs go to node-local disk and
# are copied to /project/shangjung/runs/eval/<NAME> at the end (the NAS sometimes rejects writes).
set -u
source /home_nfs/shangjung/env.sh >/dev/null 2>&1
conda activate pavas
# EVAL_HOME: alternative HOME for av-benchmark model caches (~/.cache/audioldm_eval, ~/.cache/torch),
# e.g. /dev/shm/shangjung/home on nodes whose home disk is full.
[ -n "${EVAL_HOME:-}" ] && export HOME=$EVAL_HOME
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NAME=${NAME:?set NAME}; WEIGHTS=${WEIGHTS:?set WEIGHTS}
CODE=${CODE:-/project/shangjung/PAVAS-plus-plus}
CONFIG=${CONFIG:-eval/pavas_impact20}
OUT=${OUT_BASE:-/tmp/shangjung/eval}/$NAME
mkdir -p $OUT /project/shangjung/runs/eval
cd $CODE
PORT=$((20000 + RANDOM % 20000))
torchrun --nproc_per_node=1 --rdzv-backend=c10d --rdzv-endpoint=localhost:$PORT evaluate.py --config-name $CONFIG \
  exp_id=$NAME +test.weight_path=$WEIGHTS hydra.run.dir=$OUT +output_root=$OUT "$@"
rc=$?
rsync -a $OUT /project/shangjung/runs/eval/ || { sleep 60; rsync -a $OUT /project/shangjung/runs/eval/; }
echo "[$(date '+%F %T')] [$(hostname -s)] eval $NAME rc=$rc -> /project/shangjung/runs/eval/$NAME" >> /project/shangjung/pavas_pp/logs/status.log
exit $rc
