#!/bin/bash
# Final table with 3 seeds per method + clip-paired CIs (F1@50, material acc under both judges),
# and PAVAS in both settings (phys_lr_mult 10 = gh_pavas_ft, paper setting 1 = gh_pavas_lr1_ft).
#   bash score_final_seeds.sh   (in ~/datasets/greatest_hits/feas, after gen7/{s1_,s2_,}gh_{pavas_ft,pavas_lr1_ft,m3s_v_nolab}* are pulled)
set -u
source ~/.venvs/ghfeas/bin/activate
E=~/Documents/PAVAS-plus-plus/tools/pavas_pp; G=gen7
declare -A M=([mmaudio_ft]=gh_b1cap [pavas_ft]=gh_pavas_ft [pavas_lr1]=gh_pavas_lr1_ft [pavaspp]=gh_m3s_v_nolab)
RUNS=""; METH=""
for n in mmaudio_ft pavas_ft pavas_lr1 pavaspp; do
  r=${M[$n]}; RUNS="$RUNS --run ${n}_s0=$G/$r --run ${n}_s1=$G/s1_$r --run ${n}_s2=$G/s2_$r"
  METH="$METH --method $n=$G/$r,$G/s1_$r,$G/s2_$r"
done
python $E/gh_eval.py --pp . --clf clf.pkl --no_timing $RUNS --out final_seeds_passt.json 2>&1 | grep material > final_seeds_passt.log
python $E/gh_eval.py --pp . --clf clf_clap.npz --embed clap --no_timing $RUNS --out final_seeds_clap.json 2>&1 | grep material > final_seeds_clap.log
for sub in all single multi; do
  ID=""; [ $sub != all ] && ID="--ids ids_$sub.txt"
  python $E/gh_final_seeds.py --hits gh-test-hits.json $METH --judge passt=final_seeds_passt.json --judge clap=final_seeds_clap.json \
    --ours pavaspp $ID --out final_seeds_$sub.json > final_seeds_$sub.log
  echo "$sub done"
done
# PAVAS paper setting: single-seed timing / material / caption-swap net flip, same protocol as score_final.sh
SW=""; for m in metal wood cloth rock leaf water; do SW="$SW --swap pavas_lr1_txt@pavas_lr1:$m=$G/gh_pavas_lr1_ft_txt_$m"; done
python $E/gh_eval.py --pp . --clf clf.pkl --run pavas_lr1=$G/gh_pavas_lr1_ft $SW --out final_lr1_passt.json 2>&1 | grep -E "^(pavas|swap|mean)" > final_lr1_passt.log
python $E/gh_eval.py --pp . --clf clf_clap.npz --embed clap --no_timing --run pavas_lr1=$G/gh_pavas_lr1_ft $SW --out final_lr1_clap.json 2>&1 | grep -E "material|mean" > final_lr1_clap.log
echo SEEDS_DONE
