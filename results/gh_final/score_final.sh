#!/bin/bash
# Final three-way comparison on GH test: MMAudio vs PAVAS vs PAVAS++ (ours), all fine-tuned on GH with the same recipe.
#   bash score_final.sh   (in ~/datasets/greatest_hits/feas, after gen7/gh_pavas_ft* are pulled)
set -u
source ~/.venvs/ghfeas/bin/activate
E=~/Documents/PAVAS-plus-plus/tools/pavas_pp/gh_eval.py; G=gen7
RUNS="--run mmaudio_zs=gen/gh_mmaudio --run mmaudio_ft=$G/gh_b1cap --run pavas_ft=$G/gh_pavas_ft --run pavaspp_nolab=$G/gh_m3s_v_nolab --run pavaspp_video=$G/gh_m3s_v --run pavaspp_video_w12=$G/gh_m3s_v_w12 --run pavaspp_given=$G/gh_m3b --run pavaspp_given_w12=$G/gh_m3b_mg12"
SW=""
for m in metal wood cloth rock leaf water; do
  SW="$SW --swap mmaudio_ft_txt@mmaudio_ft:$m=$G/gh_b1cap_txt_$m --swap pavas_ft_txt@pavas_ft:$m=$G/gh_pavas_ft_txt_$m"
  SW="$SW --swap pavaspp_video_w12@pavaspp_video_w12:$m=$G/gh_m3s_v_w12_evtxt_$m --swap pavaspp_given_w12@pavaspp_given_w12:$m=$G/gh_m3b_mg12_evtxt_$m"
done
for sub in all single multi; do
  ID=""; [ $sub != all ] && ID="--ids ids_$sub.txt"
  python $E --pp . --clf clf.pkl $RUNS $SW $ID --out final_passt_$sub.json 2>&1 | grep -E "^(GT|mmaudio|pavas|swap|mean)" > final_passt_$sub.log
  python $E --pp . --clf clf_clap.npz --embed clap --no_timing $RUNS $SW $ID --out final_clap_$sub.json 2>&1 | grep -E "material|mean" > final_clap_$sub.log
  echo "$sub done"
done
P=~/Documents/PAVAS-plus-plus/tools/pavas_pp/gh_paired_f1.py
python $P --hits gh-test-hits.json --a pavaspp_nolab=$G/gh_m3s_v_nolab --b mmaudio_ft=$G/gh_b1cap --b pavas_ft=$G/gh_pavas_ft > final_paired.log
python $P --hits gh-test-hits.json --a pavaspp_video=$G/gh_m3s_v --b mmaudio_ft=$G/gh_b1cap --b pavas_ft=$G/gh_pavas_ft >> final_paired.log
python $P --hits gh-test-hits.json --a pavas_ft=$G/gh_pavas_ft --b mmaudio_ft=$G/gh_b1cap >> final_paired.log
echo FINAL_DONE
