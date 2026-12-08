#!/bin/bash
# Paper-presentation hacker demo: PAVAS (our v2 reproduction, EMA step 3000) + MMAudio on the PhyAV / Greatest Hits
# subsets, with physics-knob sweeps (object_cond.inference_scale.{mass,velocity}).
H=/tmp/shangjung/hacker
W=/tmp/shangjung/runs/pavas2/pavas2_ema_s3000.pth
MM=/project/shangjung/PAVAS/weights/mmaudio_small_16k.pth
export GPU=${GPU:-1} CODE=/tmp/shangjung/code OUT_BASE=$H/out NUMBA_CACHE_DIR=/tmp/shangjung/numba_cache MPLCONFIGDIR=/tmp/shangjung/mpl
mkdir -p $H/out $H/logs
run(){ local name=$1 cfg=$2 w=$3; shift 3
  n=$(ls $H/out/$name/$name/test-sampled/000000000/*.flac 2>/dev/null | wc -l)
  [ "$n" -gt 0 ] && { echo "$(date +%T) $name: skip ($n flac)"; return; }
  echo "$(date +%T) $name: start"
  NAME=$name WEIGHTS=$w CONFIG=$cfg bash /project/shangjung/pavas_pp/eval_test.sh "$@" > $H/logs/$name.log 2>&1
  n=$(ls $H/out/$name/$name/test-sampled/000000000/*.flac 2>/dev/null | wc -l)
  echo "$(date +%T) $name: rc=$? flac=$n"; }
for ds in pa gh; do
  if [ $ds = pa ]; then CFG=eval/pa_pavas; ROOT=pa_root=$H/pa_sub; else CFG=eval/gh_pavas; ROOT=gh_root=$H/gh_sub; fi
  run hk_${ds}_mmaudio $CFG $MM $ROOT use_delta_mod=false data.ExtractedVGG_test.object_cond.enabled=false
  run hk_${ds}_pavas   $CFG $W  $ROOT
  for k in "v025 velocity=0.25" "v4 velocity=4" "m025 mass=0.25" "m4 mass=4"; do
    set -- $k; run hk_${ds}_pavas_$1 $CFG $W $ROOT object_cond.inference_scale.$2
  done
  run hk_${ds}_pavas_mv0 $CFG $W $ROOT object_cond.inference_scale.mass=0 object_cond.inference_scale.velocity=0
done
echo "$(date +%T) ALL DONE"
