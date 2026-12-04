#!/bin/bash
# Text-control and DSP baselines vs the user knob on PhyAV: composites, paired level, impact timbre, summary.
set -e
source /home_nfs/shangjung/env.sh >/dev/null 2>&1; conda activate pavas
export NUMBA_CACHE_DIR=/tmp/shangjung/numba_cache
G=/tmp/shangjung/phyav; E=/tmp/shangjung/eval; cd $G
python compose11.py text_s_w pa_mm_text_strong pa_mm_text_weak
python compose11.py text_s_n pa_mm_text_strong pa_mmaudio
gen(){ echo $E/$1/$1/test-sampled/000000000; }
python pair_level.py --meta pa-meta.tsv --gt gt_audio --run MMAudio=$(gen pa_mmaudio) \
  --run text_s_n=$G/text_s_n --run text_s_w=$G/text_s_w --run gain_s4=$G/gain_mm_s4 \
  --run dsp_gain_s4=$G/dsp_gain_s4 --run dsp_tilt_s4=$G/dsp_tilt_s4 \
  --run knob10=$G/knob_s4_w1 --run knob11=$G/knob11_s4_w1 --out pair_level_text_dsp.json > pair_level_text_dsp.txt
for n in text_s_n text_s_w dsp_gain_s4 dsp_tilt_s4; do python timbre_pairs.py pa-meta.tsv $G/$n timbre_$n.json; done
[ -f timbre_gt.json ] || python timbre_pairs.py pa-meta.tsv $G/gt_audio timbre_gt.json
echo done
