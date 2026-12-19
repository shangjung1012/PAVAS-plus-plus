# tools/pavas_pp: Greatest Hits pipeline for PAVAS++

Scripts behind the final MMAudio vs PAVAS vs PAVAS++ comparison on Greatest Hits. They were run on our cluster and
contain hard-coded node-local paths (`/tmp/shangjung/...`, `/dev/shm/shangjung/...`, `/project/data/...`); change
them before use. Results and score files: [`results/gh_final/`](../../results/gh_final/).

| Step | Script | Notes |
|---|---|---|
| Clips + annotations | `gh_prepare.py` | 8 s windows from `vis-data-256` (official train / test split; 41 train videos held out for val), captions naming the main material, `gh-<split>-events.json` (time, material, action per hit) |
| Train / val features | `gh_train_features.sh` | MMAudio 16k feature caches, val GT audio and av-benchmark cache |
| Test features | `gh_features.sh` | MMAudio cache, CLIP patches, PPE (`ppe_fast.py`), GT audio, av-benchmark cache |
| PPE for PAVAS | `gh_ppe_worker.sh`, `ppe_fast.py` | PAVAS's mass / segmentation / velocity on train + val (in-process CUT3R, same outputs as upstream) |
| CLIP patches | `clip_extract_spawn.py` | runs PAVAS's patch extractor with spawn-started workers |
| Caption swaps | `gh_text_cache.py`, `gh_feas/gh_text_swap.py` | feature caches with one caption for every clip (generic caption, or "hitting <material> ...") |
| Contact detector | `gh_contact_detector.py` | CLIP / Synchformer features → 1-D conv per-frame contact probability; `--ensemble 5 --kfold 5` gives the cross-fitted train curves |
| Edited events | `gh_events_edit.py` | material / action swaps, time shifts, detector contacts in place of annotations |
| Train | `gh_train.sh` | `RUN_NAME=... CONFIG=train/gh_event_soft GPUS=0 bash gh_train.sh [hydra overrides]` |
| Generate | `gh_eval_queue.sh` | job list `name|weights|overrides` → test-set generation + av-benchmark metrics |
| End-to-end PAVAS baseline | `gh_pavas_pipeline.sh`, `gh_final_extra.sh` | train PAVAS on GH and generate (incl. seeds and caption swaps) |
| Retrieval oracle | `gh_retrieval.py` | pastes real train-set hits at the contact times |
| Onset metrics | `gh_onset_metrics.py`, `gh_paired_f1.py` | onset F1 at ±50 / ±100 ms vs annotations, chance baseline, paired bootstrap |
| Material judges | `gh_feas/material_probe.py`, `gh_eval.py` | PaSST + LR and LAION-CLAP + LR classifiers trained on real GH audio; accuracy and net flip of material swaps |
| Final table | `gh_final_seeds.py`, `avbench_dir.py` | 3-seed means and clip-paired CIs; av-benchmark metrics for any audio directory |
| CPU test | `test_event.py` | event tracks, zero-init, gradients of the event branch (needs `mmaudio_small_16k.pth`) |
| Results page | `demo/pick_gh_final.py`, `demo/build_gh_final.py` | picks listening examples and builds a static results page |
| Slide / project-page clips | `slides/pick_slides.py`, `slides/build_media.py` | 4 s clips, posters and onset-strip data (`project_page/static/js/clips.js`) |

`gh_feas/contact_probe.py` is the early feasibility probe for predicting contacts from video.
