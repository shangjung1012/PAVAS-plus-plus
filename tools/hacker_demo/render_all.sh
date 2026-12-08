#!/bin/bash
# Render every demo clip: A_<id>.mp4 (GT / MMAudio / PAVAS) and C_<id>.mp4 (PAVAS knob sweep).
#   DS=pa|gh bash render_all.sh
set -u
source /home_nfs/shangjung/env.sh >/dev/null 2>&1; conda activate pavas
H=/tmp/shangjung/hacker; O=$H/out; V=$H/viz; mkdir -p $V
f(){ echo $O/$1/$1/test-sampled/000000000/$2.flac; }
if [ "$DS" = pa ]; then R=/tmp/shangjung/phyav; HITS=""; else R=/project/data/greatest_hits/pavaspp; HITS="--hits $R/gh-test-hits.json"; fi
tail -n +2 $H/${DS}_sub/mmaudio_cache/vgg-$DS-test.tsv | while IFS=$'\t' read -r id label rest; do
  if [ "$DS" = pa ]; then
    gid=${id#pa_}; gid=${gid%_*}; side=${gid##*_}; gid=${gid%_*}
    note=$(awk -F'\t' -v g=$gid '$1==g{print $3" ["$2"]"}' $R/groups.tsv)
    title="PhyAV ($side side): $note"
  else title="Greatest Hits: $label"; fi
  [ -f $V/A_$id.mp4 ] || python $H/ppe_viz.py --video $R/video/$id.mp4 --ppe $R/ppe --id $id --out $V/A_$id.mp4 $HITS \
    --audio GT=$R/gt_audio/$id.wav --audio MMAudio=$(f hk_${DS}_mmaudio $id) --audio PAVAS=$(f hk_${DS}_pavas $id) \
    --audio-track PAVAS --title "$title" < /dev/null
  [ -f $V/C_$id.mp4 ] || python $H/ppe_viz.py --video $R/video/$id.mp4 --ppe $R/ppe --id $id --out $V/C_$id.mp4 $HITS \
    --audio "v_x0.25=$(f hk_${DS}_pavas_v025 $id)" --audio "v_x1=$(f hk_${DS}_pavas $id)" \
    --audio "v_x4=$(f hk_${DS}_pavas_v4 $id)" --audio "m_x4=$(f hk_${DS}_pavas_m4 $id)" --audio "mv0=$(f hk_${DS}_pavas_mv0 $id)" \
    --audio-track v_x4 --title "PAVAS knob sweep | $title" < /dev/null
done 2>&1 | grep -v Warn
echo "render $DS done: $(ls $V/A_*.mp4 | wc -l) A, $(ls $V/C_*.mp4 | wc -l) C"
