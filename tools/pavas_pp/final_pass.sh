#!/usr/bin/env bash
# Wait until all 87 train chunks are done and no chunk is claimed, then run the full-shard PPE
# pipeline once per train shard (run_queue tasks ppe0/ppe1 on gpu3 GPU 0/1) to pick up anything
# the chunks missed and write each shard's complete summary.
C=/project/shangjung/pavas_pp/chunks
while :; do
  n=$(ls $C/done 2>/dev/null | grep -c '^[0-9][0-9][0-9]_s[01]$')
  real_claims=$(ls $C/claims 2>/dev/null | grep -c '^[0-9][0-9][0-9]_s[01]$')
  left=$(for f in $C/[0-9][0-9][0-9]_s[01].txt; do b=$(basename $f .txt); [ -e $C/done/$b ] || [ "$(cat $C/tries/$b 2>/dev/null || echo 0)" -ge 3 ] || echo $b; done | wc -l)
  [ "$left" = 0 ] && [ "$real_claims" = 0 ] && ! pgrep -u $USER -f "pavas_pp/ppe_fast.py" >/dev/null && break
  sleep 120
done
echo "[$(date '+%F %T')] [gpu3] all chunks finished ($n done); starting full-shard final pass" >> /project/shangjung/pavas_pp/logs/status.log
tmux kill-session -t pavas_gapmover 2>/dev/null
rm -rf /project/shangjung/pavas_pp/claims/ppe0 /project/shangjung/pavas_pp/claims/ppe1
tmux new-session -d -s pavas_f0 "GPU=0 TASKS=ppe0 bash /project/shangjung/pavas_pp/run_queue.sh"
tmux new-session -d -s pavas_f1 "GPU=1 TASKS=ppe1 bash /project/shangjung/pavas_pp/run_queue.sh"
