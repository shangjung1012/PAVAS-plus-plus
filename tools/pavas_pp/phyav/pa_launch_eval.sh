#!/bin/bash
# gpu5: wait until PPE shards 0-2 are done here and shard 3 has been merged from gpu6 (flag file), then run
# the PhyAV eval queue with one worker per GPU.
G=/tmp/shangjung/phyav
until [ -f $G/done/ppe_0 ] && [ -f $G/done/ppe_1 ] && [ -f $G/done/ppe_2 ] && [ -f $G/done/ppe_3_merged ]; do sleep 60; done
for g in 0 1; do
  tmux new -d -s pavas_pa_eval$g "env GPU=$g QDIR=$G/evalq JOBS=$G/eval_jobs_pa.txt CODE=/tmp/shangjung/code OUT_BASE=/tmp/shangjung/eval NUMBA_CACHE_DIR=/tmp/shangjung/numba_cache bash /tmp/shangjung/eval_queue.sh"
  sleep 20
done
