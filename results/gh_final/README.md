# Greatest Hits final-project results (MMAudio vs PAVAS vs PAVAS++)

Score files behind the numbers in `RESULTS.md` (copy of reports/期末專題實驗結果.md, 2026-12-10).

- `final_seeds_{all,single,multi}.{json,log}`: main table, 3 seeds per method, clip-paired bootstrap CIs (tools/pavas_pp/gh_final_seeds.py); per-clip judge outputs in `final_seeds_{passt,clap}.json`
- `final_{passt,clap}_{all,single,multi}.json`, `final_lr1_*.json`, `final_paired.log`: seed-0 scoring incl. caption / event material swaps (score_final.sh)
- `seed{0,1,2}_{passt,clap}.json`, `score_w1824.json`, `score_clapjudge.json`, `score_r4*.json`: ablations (given contacts, guidance strength, judges)
- `eval_baseline.json`, `eval_r1*.json`: MMAudio zero-shot / retrieval baselines; `contact_*.json`: contact detector
- `scores_gpu7/`: rounds 1-3, shift test, av-benchmark summaries
- Audio-quality metrics (FD / KL / DeSync) per run are in the generation logs (backup: ~/datasets/pavaspp_final/eval_logs).
