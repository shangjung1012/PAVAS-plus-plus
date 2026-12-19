"""Run MMAudio's training/extract_video_training_latents.py on one split of our subset,
without editing the MMAudio repo (overrides its hardcoded config).

torchrun --standalone --nproc_per_node=N extract_mmaudio_cache.py \
    --split train --tsv /project/data/vggsound/subset_impact20/vgg-train.tsv \
    --video_root /project/data/vggsound/video --mode 16k \
    --latent_dir /tmp/$USER/mmaudio_latents/train --output_dir /project/data/vggsound/mmaudio_cache
"""
import argparse
import importlib.util
import sys
from pathlib import Path

MMAUDIO = Path("/project/shangjung/MMAudio")
EXT = Path("/project/shangjung/PAVAS/ext_weights")

p = argparse.ArgumentParser()
p.add_argument("--split", required=True)
p.add_argument("--tsv", required=True)
p.add_argument("--video_root", required=True)
p.add_argument("--mode", choices=["16k", "44k"], default="16k")
p.add_argument("--batch_size", type=int, default=16)
p.add_argument("--num_workers", type=int, default=16)
p.add_argument("--clip_chunk", type=int, default=64,
               help="frames per CLIP ViT-H forward; MMAudio sends the whole batch at once, "
                    "which OOMs on 24 GB GPUs. Output is identical (per-frame encoder).")
p.add_argument("--normalize_audio", choices=["auto", "true", "false"], default="auto",
               help="peak-normalise the audio before encoding (MMAudio does this for its train split); auto = split == 'train'")
ours, rest = p.parse_known_args()

from mmaudio.model.utils.features_utils import FeaturesUtils  # noqa: E402

_orig_clip = FeaturesUtils.encode_video_with_clip


def _chunked_clip(self, x, batch_size=-1):
    return _orig_clip(self, x, batch_size=ours.clip_chunk if batch_size < 0 else batch_size)


FeaturesUtils.encode_video_with_clip = _chunked_clip

spec = importlib.util.spec_from_file_location(
    "mm_extract", MMAUDIO / "training" / "extract_video_training_latents.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

if ours.mode == "16k":
    m.SAMPLING_RATE, m.NUM_SAMPLES = 16000, 128000
    m.vae_path, m.bigvgan_path = str(EXT / "v1-16.pth"), str(EXT / "best_netG.pt")
else:
    m.SAMPLING_RATE, m.NUM_SAMPLES = 44100, 353280
    m.vae_path, m.bigvgan_path = str(EXT / "v1-44.pth"), None
m.mode = ours.mode
m.synchformer_ckpt = str(EXT / "synchformer_state_dict.pth")
m.BATCH_SIZE, m.NUM_WORKERS = ours.batch_size, ours.num_workers
m.data_cfg = {ours.split: {"root": ours.video_root, "subset_name": ours.tsv,
                           "normalize_audio": (ours.split == "train") if ours.normalize_audio == "auto"
                           else ours.normalize_audio == "true"}}

sys.argv = [sys.argv[0]] + rest  # --latent_dir / --output_dir go to MMAudio's parser
m.extract()
m.distributed.destroy_process_group()
