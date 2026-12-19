<div align="center">

# PAVAS++: Event-Conditioned Video-to-Audio for Impact Sounds

*When does it hit, and what does it hit?*

蔡尚融, 張盛瑋, 賴邑城, 周廷威

Image and Video Generation (IVG) Final Project · Group 4

<a href="https://shangjung1012.github.io/PAVAS-plus-plus/"><img src="https://img.shields.io/badge/Project%20Page-PAVAS%2B%2B-A8423A?style=flat-square" alt="Project Page"></a>
<a href="https://docs.google.com/presentation/d/1sQCfujfQ7ML7vfrcKaE1uU4OqEzu6V-lmJo3cQFXALA/edit?usp=sharing"><img src="https://img.shields.io/badge/Slides-Google%20Slides-F4B400?style=flat-square" alt="Slides"></a>
<a href="results/gh_final/RESULTS.md"><img src="https://img.shields.io/badge/Results-Greatest%20Hits-3A3938?style=flat-square" alt="Results"></a>
<a href="https://github.com/SonyResearch/PAVAS"><img src="https://img.shields.io/badge/Built%20on-PAVAS-0F766E?style=flat-square" alt="Built on PAVAS"></a>

</div>

PAVAS++ adds an **event** condition to MMAudio: a 31.25 fps track that says *when* each contact happens, whether it
is a hit or a scratch, and *what* material it touches. A zero-initialised `EventEncoder` adds the tracks to MMAudio's
frame-wise adaLN. At test time the contacts come from a small video contact detector, so no annotations are needed.
The listening examples (the same clips as in the slides) are on the [project page](https://shangjung1012.github.io/PAVAS-plus-plus/).

<p align="center"><img src="project_page/static/images/method.svg" alt="PAVAS++ architecture" width="820"></p>

## Results

Greatest Hits, 244 test clips. MMAudio, PAVAS and PAVAS++ are all fine-tuned from MMAudio-S-16k on the same
5,440 training clips with the same recipe and captions. Video only: PAVAS++ uses its detected contacts and the
caption's material. Mean ± sd over 3 seeds.

| Metric | Real | MMAudio | PAVAS | **PAVAS++ (ours)** |
|---|---|---|---|---|
| Hit timing F1@50 ↑ | 0.845 | 0.577 ± 0.007 | 0.568 ± 0.005 | **0.607 ± 0.009** |
| Material acc., PaSST judge (%) ↑ | 57.4 | 40.6 ± 1.0 | 38.8 ± 1.8 | **50.6 ± 1.7** |
| Material acc., CLAP judge (%) ↑ | 48.3 | 38.8 ± 2.2 | 36.4 ± 0.7 | **40.9 ± 1.2** |
| FD-PaSST ↓ | — | 224.5 ± 1.9 | 226.2 ± 2.1 | **221.2 ± 0.6** |
| DeSync | 0.490 | 0.307 | **0.281** | 0.355 |

PAVAS++ − MMAudio, 95% clip-paired CI: F1 +0.030 [+0.018, +0.042], PaSST +9.9 [+6.1, +13.9], CLAP +2.1 [−0.8, +5.1]
(not significant). Against PAVAS all three are significant (+0.038, +11.7, +4.5).

The event tracks also work as controls, which neither baseline offers:

- **Given contact times:** hit-timing F1@50 0.929, above the real recording (0.845). Shift every contact by +0.25 s and the hits follow (F1 0.856 against the shifted times).
- **Change the material:** net flip to the target material +39.9 points (video only, PaSST judge), against +8.5 for editing MMAudio's caption and +7.9 for an EQ transfer.

Full tables, ablations, limitations and the score files are in [`results/gh_final/RESULTS.md`](results/gh_final/RESULTS.md) (Traditional Chinese).

## What is in this repository

The code is the [PAVAS](https://github.com/SonyResearch/PAVAS) release plus our changes:

| Path | Contents |
|---|---|
| `pavas/core/model/networks.py` | `EventEncoder` and the event branch; zero-init applied after MMAudio's weight init (also fixes PAVAS's physics adapter) |
| `pavas/core/data/event_tracks.py` | contact / action / material tracks at 31.25 fps, incl. soft contact curves from the detector |
| `pavas/core/runner.py` | event-only samples, material guidance (`phys_guidance=material`), `phys_lr_mult` |
| `configs/train/gh_*.yaml`, `configs/eval/gh_*.yaml`, `configs/data/gh.yaml` | Greatest Hits training and evaluation |
| `tools/pavas_pp/` | data preparation, contact detector, training / generation launchers, metrics ([README](tools/pavas_pp/README.md)) |
| `results/gh_final/` | results write-up and the score files behind every number |
| `project_page/` | the project page (deployed to GitHub Pages by `.github/workflows/pages.yml`) |

`pavas/core` still contains options from our earlier pilot (velocity vectors, impulse, gain augmentation, level and
timbre paths). They are off by default and not used by the final models; the pilot code and configs are kept on the
[`pavas-pp` branch](https://github.com/shangjung1012/PAVAS-plus-plus/tree/pavas-pp) (tag `pavas-pp-archive`).

### Models

| Name in the results | Config | Run |
|---|---|---|
| MMAudio (GH fine-tune) | `train/gh_b1` | `gh_b1cap` |
| PAVAS (GH fine-tune) | `train/gh_pavas` with `phys_lr_mult=1.0` (paper setting) | `gh_pavas_lr1` |
| PAVAS++ (ours), video only | `train/gh_event_soft` | `gh_m3s` |
| PAVAS++, given contacts (control experiments) | `train/gh_event_eo` | `gh_m3b` |

All runs: 6,000 iterations, batch 64, lr 1e-5 (dropped at 4,000 and 5,500), EMA weights.

## Reproducing

Set up the environment and external weights as in [INSTALL.md](INSTALL.md) (PAVAS's instructions; MMAudio-S-16k
weights are the starting point). The scripts in `tools/pavas_pp/` were written for our cluster: they contain
hard-coded node-local paths (`/tmp/shangjung/...`) that you will need to change.

1. **Data.** Download Greatest Hits (`vis-data-256`) and cut 8 s clips with their hit annotations:
   `python tools/pavas_pp/gh_prepare.py --split all ...`
2. **Features.** MMAudio feature caches for train / val (`gh_train_features.sh`) and test (`gh_features.sh`, which
   also runs PPE and av-benchmark GT caches). PAVAS additionally needs PPE on train / val (`gh_ppe_worker.sh`) and
   CLIP patch features (`clip_extract_spawn.py`).
3. **Contact detector.** `python tools/pavas_pp/gh_contact_detector.py --feat clip --ensemble 5 --kfold 5 ...` writes the
   cross-fitted train curves and the test predictions used by `train/gh_event_soft`.
4. **Train.** For example
   ```bash
   torchrun --standalone --nproc_per_node=2 train.py --config-name train/gh_event_soft \
     exp_id=gh_m3s weights=weights/mmaudio_small_16k.pth gh_root=<prepared GH dir>
   ```
   (`tools/pavas_pp/gh_train.sh` wraps the same call.)
5. **Generate.** `evaluate.py --config-name eval/gh_event` (MMAudio, PAVAS++) or `eval/gh_pavas_ft` (PAVAS), with
   `+test.weight_path=<ema weights>`. For PAVAS++ add `object_cond.event.enable=true` and the detector's
   events / contact curve; `phys_guidance=material phys_cfg_strength=12` turns on material guidance.
   `tools/pavas_pp/gh_eval_queue.sh` runs a job list.
6. **Score.** Onset F1 (`gh_onset_metrics.py`), material judges and swaps (`gh_eval.py`), seeds and paired CIs
   (`gh_final_seeds.py`); `results/gh_final/score_final*.sh` are the exact calls.

## Acknowledgements

Built on [PAVAS](https://github.com/SonyResearch/PAVAS) and [MMAudio](https://github.com/hkchengrex/MMAudio), and
evaluated with [av-benchmark](https://github.com/hkchengrex/av-benchmark), PaSST and LAION-CLAP on the
[Greatest Hits](https://andrewowens.com/vis/) dataset. The project page uses the
[Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template).
PAVAS's license and third-party notices are kept in [LICENSE](LICENSE), [NOTICE](NOTICE) and
[third_party_licenses/](third_party_licenses/).

## Citation

```bibtex
@misc{pavaspp2026,
  title  = {{PAVAS++}: Event-Conditioned Video-to-Audio for Impact Sounds},
  author = {蔡尚融 and 張盛瑋 and 賴邑城 and 周廷威},
  note   = {Image and Video Generation final project, Group 4},
  year   = {2026},
  url    = {https://github.com/shangjung1012/PAVAS-plus-plus}
}
```

Please also cite PAVAS and MMAudio:

```bibtex
@inproceedings{hyun2026pavas,
  title={PAVAS: Physics-Aware Video-to-Audio Synthesis},
  author={Hyun-Bin, Oh and Takida, Yuhta and Uesaka, Toshimitsu and Oh, Tae-Hyun and Mitsufuji, Yuki},
  booktitle={CVPR},
  year={2026}
}

@inproceedings{cheng2025taming,
  title={{MMAudio}: Taming Multimodal Joint Training for High-Quality Video-to-Audio Synthesis},
  author={Cheng, Ho Kei and Ishii, Masato and Hayakawa, Akio and Shibuya, Takashi and Schwing, Alexander and Mitsufuji, Yuki},
  booktitle={CVPR},
  year={2025}
}
```
