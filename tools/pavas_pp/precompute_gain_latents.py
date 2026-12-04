"""Precompute gain-shifted audio latents for physics-consistent gain augmentation (PAVAS++ v5).

For every clip of a split, the audio is read exactly like MMAudio's latent extraction
(mmaudio/data/extraction/vgg_sound.py: mono, peak-normalised to 0.95 for train, Kaiser resample to
16 kHz, first 128000 samples), converted to the log10 magnitude mel, and for each gain g (dB) the mel
log10(g * |mel|) = mel + g/20 (floor re-clamped) is VAE-encoded. The mel is linear in the waveform
amplitude before the log, so this equals encoding the un-clipped audio scaled by g, with no VAE
decode round trip. Output (rows in the order of <mmaudio_cache>/vgg-<split>.tsv):
  <out>/<split>_gain_latents.npy   float16 (N, K, 250, 20) posterior means
  <out>/<split>_gain_meta.json     {"gains_db": [...], "ids": [...]}
A g = 0 row is re-encoded too and compared against the cached latents as a check.

v11 options:
  --offset_db O  every variant is also shifted by O dB (e.g. -12): the reference level of the training targets
                 drops, so the model has headroom to make an impact louder without leaving the range the
                 VAE / vocoder saw (the training audio is peak-normalised to 0.95).
  --transient 1  the gain acts only on the loud (impact) frames: frame level e(t) (dB of the mean mel
                 magnitude), weight w(t) = clip((e(t) - median_t e) / 6 dB, 0, 1), |mel'| = |mel| * g^w(t).
                 A harder impact makes the impact and its ring louder, not the room noise between impacts.
                 Checked through VAE encode / decode at -12 dB offset (64 train clips): g = +12 dB -> peak
                 +10.6 dB, 10th-percentile floor 0.0 dB; g = -12 dB -> peak -7.8 dB, floor -0.2 dB.
                 (A per-bin background split was tried first: the VAE round trip kept only +4 dB of a +12 dB
                 gain and moved the floor as much as the peak.)

  python tools/pavas_pp/precompute_gain_latents.py --tsv <mmaudio_cache>/vgg-train.tsv \
      --memmap <mmaudio_cache>/vgg-train --video_root /project/data/vggsound/video --out <dir>
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio
from tensordict import TensorDict
from torch.utils.data import DataLoader, Dataset
try:
    from torchaudio.io import StreamingMediaDecoder
except ImportError:   # older torchaudio (pavas env)
    from torchaudio.io import StreamReader as StreamingMediaDecoder

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pavas'))
from core.ext.autoencoder.autoencoder import AutoEncoderModule  # noqa: E402
from core.ext.mel_converter import get_mel_converter  # noqa: E402

SR, NS = 16000, 128000


class AudioOnly(Dataset):
    def __init__(self, ids, root, normalize):
        self.ids, self.root, self.normalize, self.resampler = ids, Path(root), normalize, {}

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        vid = self.ids[i]
        try:
            r = StreamingMediaDecoder(str(self.root / f'{vid}.mp4'))
            r.add_basic_audio_stream(frames_per_chunk=2 ** 30)
            r.fill_buffer()
            a = r.pop_chunks()[0]
            sr = int(r.get_out_stream_info(0).sample_rate)
            a = a.transpose(0, 1).mean(dim=0)
            if self.normalize:
                m = a.abs().max()
                if m <= 1e-6:
                    raise RuntimeError('silent')
                a = a / m * 0.95
            if sr != SR:
                if sr not in self.resampler:
                    self.resampler[sr] = torchaudio.transforms.Resample(
                        sr, SR, lowpass_filter_width=64, rolloff=0.9475937167399596,
                        resampling_method='sinc_interp_kaiser', beta=14.769656459379492)
                a = self.resampler[sr](a)
            if a.shape[0] < NS:
                raise RuntimeError('short')
            return {'i': i, 'audio': a[:NS], 'ok': True}
        except Exception:
            return {'i': i, 'audio': torch.zeros(NS), 'ok': False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tsv', required=True)
    ap.add_argument('--memmap', required=True)
    ap.add_argument('--video_root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='train')
    ap.add_argument('--gains', type=float, nargs='+', default=[-12, -9, -6, -3, 3, 6])
    ap.add_argument('--normalize', type=int, default=1)
    ap.add_argument('--offset_db', type=float, default=0.0)
    ap.add_argument('--transient', type=int, default=0)
    ap.add_argument('--mask_pct', type=float, default=50.0)
    ap.add_argument('--mask_ramp_db', type=float, default=6.0)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--workers', type=int, default=24)
    a = ap.parse_args()
    ids = pd.read_csv(a.tsv, sep='\t', dtype={'id': str})['id'].tolist()
    cached = TensorDict.load_memmap(a.memmap)['mean']
    assert cached.shape[0] == len(ids), (cached.shape, len(ids))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    K = len(a.gains)
    lat = np.lib.format.open_memmap(out / f'{a.split}_gain_latents.npy', mode='w+', dtype=np.float16,
                                    shape=(len(ids), K, cached.shape[1], cached.shape[2]))
    ok = np.zeros(len(ids), dtype=bool)
    dev = 'cuda'
    ae = AutoEncoderModule(vae_ckpt_path=str(ROOT / 'ext_weights/v1-16.pth'),
                           vocoder_ckpt_path=str(ROOT / 'ext_weights/best_netG.pt'), mode='16k',
                           need_vae_encoder=True).to(dev).eval()
    melc = get_mel_converter('16k').to(dev)
    floor = math.log10(1e-5)
    errs = []
    loader = DataLoader(AudioOnly(ids, a.video_root, bool(a.normalize)), batch_size=a.batch,
                        num_workers=a.workers, shuffle=False)
    with torch.inference_mode():
        for n, b in enumerate(loader):
            idx = b['i'].numpy(); good = b['ok'].numpy().astype(bool)
            mel = melc(b['audio'].to(dev))                                     # (B, 80, T) log10
            z0 = ae.encode(mel).mean.transpose(1, 2).float().cpu()             # (B, 250, 20)
            ref = cached[idx].float()
            rel = ((z0 - ref).norm(dim=(1, 2)) / ref.norm(dim=(1, 2)))
            errs += rel[torch.from_numpy(good)].tolist()
            if a.transient:
                e = 20.0 * torch.log10((10.0 ** mel).mean(dim=1) + 1e-9)       # (B, T) frame level, dB
                th = torch.quantile(e, a.mask_pct / 100.0, dim=1, keepdim=True)
                w = ((e - th) / a.mask_ramp_db).clamp(0, 1).unsqueeze(1)      # (B, 1, T) impact frames
            for k, g in enumerate(a.gains):
                if a.transient:
                    mg = mel + (w * g + a.offset_db) / 20.0
                else:
                    mg = mel + (g + a.offset_db) / 20.0
                zg = ae.encode(mg.clamp(min=floor)).mean.transpose(1, 2)
                lat[idx, k] = zg.float().cpu().numpy().astype(np.float16)
            ok[idx] = good
            if n % 20 == 0:
                print(f'{n * a.batch}/{len(ids)}  g=0 rel err median {np.median(errs):.4f} '
                      f'p95 {np.percentile(errs, 95):.4f}  failed {int((~ok[:idx.max() + 1]).sum())}', flush=True)
    lat.flush()
    json.dump({'gains_db': a.gains, 'offset_db': a.offset_db, 'transient': a.transient, 'ids': ids, 'ok': ok.tolist(),
               'g0_rel_err_median': float(np.median(errs)), 'g0_rel_err_p95': float(np.percentile(errs, 95))},
              open(out / f'{a.split}_gain_meta.json', 'w'))
    print(f'done: {int(ok.sum())}/{len(ids)} ok; g=0 vs cached latents rel err median {np.median(errs):.4f}, '
          f'p95 {np.percentile(errs, 95):.4f}')


if __name__ == '__main__':
    main()
