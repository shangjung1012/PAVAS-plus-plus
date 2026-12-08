#!/usr/bin/env bash
# Fine-tune on Greatest Hits (train/gh_b1, train/gh_event), everything node-local.
#   RUN_NAME=gh_b1cap CONFIG=train/gh_b1 GPUS=0 bash gh_train.sh [hydra overrides...]
#   RUN_NAME=gh_b1    CONFIG=train/gh_b1 GPUS=1 bash gh_train.sh gh_text=-generic
#   RUN_NAME=gh_m3    CONFIG=train/gh_event GPUS=0 bash gh_train.sh
# NOTE: env.sh exports EXP (another project), so the run name variable is RUN_NAME.
# PYENV: conda env root; a node-local copy (rsync of the env) avoids minutes of NFS imports on slow nodes.
set -u
PYENV=${PYENV:-$([ -x /tmp/shangjung/envs/pavas/bin/python ] && echo /tmp/shangjung/envs/pavas || echo /home_nfs/shangjung/conda/envs/pavas)}
export PATH=$PYENV/bin:$PATH
# node-local copy of the CLIP ViT-H weights (7.4 GB) when present: the NAS read takes most of an hour on slow nodes
export HF_HUB_CACHE=$([ -d /tmp/shangjung/hf_cache/hub/models--apple--DFN5B-CLIP-ViT-H-14-384 ] && echo /tmp/shangjung/hf_cache/hub || echo /project3/shangjung/hf_cache/hub)
export NUMBA_CACHE_DIR=/tmp/shangjung/numba_cache
TR=${TRAIN_ROOT:-/tmp/shangjung}
[ -n "${EVAL_HOME:-}" ] && export HOME=$EVAL_HOME
export CUDA_VISIBLE_DEVICES=${GPUS:-0} OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200
NG=$(echo $CUDA_VISIBLE_DEVICES | tr , '\n' | wc -l)
NAME=${RUN_NAME:?set RUN_NAME}
CODE=${CODE:-$TR/code_gh}
CONFIG=${CONFIG:-train/gh_b1}
RUN=$TR/runs/$NAME
L=$TR/pavas_logs/$NAME
mkdir -p $RUN $L
cd $CODE
setsid python -m torch.distributed.run --standalone --nproc_per_node=$NG train.py --config-name $CONFIG \
  exp_id=$NAME weights=${WEIGHTS:-$TR/weights/mmaudio_small_16k.pth} gh_root=${GH_ROOT:-$TR/gh/pp} \
  hydra.run.dir=$RUN num_workers=${NUM_WORKERS:-6} +val_num_workers=2 "$@" &
TP=$!
echo $TP > $L/train.pgid
wait $TP
echo "TRAIN_EXIT rc=$? $NAME"
