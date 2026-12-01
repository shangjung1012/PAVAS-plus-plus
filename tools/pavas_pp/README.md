# pavas_pp: data pipeline and training scripts (subset_impact20)

Cluster scripts used to build the PAVAS baseline on the VGGSound `subset_impact20` subset
(10 VGG-Impact classes + 10 non-impact classes). Paths are hard-coded for our cluster
(`/project/data/vggsound` on the NAS, node-local NVMe at `/tmp/shangjung`), and every script
sources `/home_nfs/shangjung/env.sh` and activates conda env `pavas`. Deployed copies are run from `/project/shangjung/pavas_pp/`.

| Step | Script | Notes |
|---|---|---|
| Subset TSVs | `make_subset.py` | writes `subset_impact20/vgg-{train,val,test}.tsv` |
| Features + PPE queue | `run_queue.sh` (`GPU=<id> TASKS="features ppe0 ppe1"`) | MMAudio cache (`extract_mmaudio_cache.py`), CLIP patches (`clip_extract_spawn.py`), PPE shards via `ppe_fast.py`; mkdir claims, retries, stall watchdog, NAS ENOSPC waits |
| Feature check | `verify_features.py` | |
| PPE (fast) | `ppe_fast.py` | wraps upstream `run_ppe_pipeline.py`: in-process CUT3R, adopts finished discovery on rerun, per-process manifests, `PPE_INCLUDE` id filter |
| PPE seg gaps | `ppe_failsig.py` | clips whose Florence-2 chunk start has no box fail deterministically; accepted after 2 identical failures (upstream drops them too) |
| Chunked PPE (multi-GPU) | `make_chunks.py`, `chunk_worker.sh`, `final_pass.sh` | 100-clip chunks claimed by workers, then a full-shard pass |
| PPE validation | `validate_ppe.py` | parses every mass json / mask npz / velocity csv the loader will read |
| GT caches | `make_gt_cache.sh` | av-benchmark GT features for val/test |
| Copy to local NVMe | `copy_feats.sh`, `copy_ppe.sh` | training reads only node-local data (NAS is 1 Gbps) |
| Train | `train_pavas.sh` (`GPUS=0,1 bash train_pavas.sh [hydra overrides]`) | run dir on local disk, mirrored to the NAS every 10 min; torchrun under setsid |
| Supervise | `supervise_train.sh` | restarts on crash/stall (resumes from `ckpt_last`), moves a 1-GPU run to 2 GPUs when the second frees up |

Baseline run: `GPUS=0,1 NUM_WORKERS=8 bash train_pavas.sh +val_num_workers=3 save_checkpoint_interval=1000`
(global batch 64, 10k iterations, see `configs/train/pavas_impact20.yaml`).

Note: `env.sh` exports `EXP` for another project, so these scripts never use `$EXP` (`RUN_NAME` instead).
