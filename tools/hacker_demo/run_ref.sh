#!/bin/bash
# Reference runs for the knob sweep: an identical rerun (determinism) and a different seed (seed spread).
until grep -q "ALL DONE" /tmp/shangjung/hacker/run_all.log; do sleep 30; done
source <(sed -n '/^H=/,/^  echo "$(date +%T) $name: rc/p' /tmp/shangjung/hacker/run_all.sh)
for ds in pa gh; do
  if [ $ds = pa ]; then CFG=eval/pa_pavas; ROOT=pa_root=$H/pa_sub; else CFG=eval/gh_pavas; ROOT=gh_root=$H/gh_sub; fi
  run hk_${ds}_pavas_rep   $CFG $W $ROOT
  run hk_${ds}_pavas_seed2 $CFG $W $ROOT seed=2
done
echo "$(date +%T) REF DONE"
