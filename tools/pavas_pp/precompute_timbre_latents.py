"""Precompute timbre-edited audio latents for the PAVAS++ v7 material controls.

Two physically motivated edits of the real training audio, done on the linear STFT magnitude before
the mel filterbank (the same front end as mmaudio's 16k MelConverter), then VAE-encoded:
  pitch / size  : every frequency scaled by k = 2^(st/12)  (modal frequencies ~ 1/size: a larger
                  object of the same material rings lower). |S'(f)| = |S(f/k)|.
  damping       : extra decay after each detected onset, attenuation(t, f) = rate * (f/1 kHz)^0.5 * dt
                  dB (high partials die faster, as in wood / plastic vs metal); rate < 0 lengthens the
                  ring (gain capped at +12 dB).
The conditioning value of a variant is [st / 12 (octaves), rate / 40 (dB/s at 1 kHz)].
Output (rows in the order of <mmaudio_cache>/vgg-<split>.tsv):
  <out>/<split>_timbre_latents.npy  float16 (N, K, 250, 20)
  <out>/<split>_timbre_meta.json    {"variants": [[st, rate], ...], "cond": [[..],..], "ids": [...], "ok": [...]}
  python tools/pavas_pp/precompute_timbre_latents.py --tsv <cache>/vgg-train.tsv --memmap <cache>/vgg-train \
      --video_root /project/data/vggsound/video --out <dir>
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pavas'))
sys.path.insert(0, str(ROOT / 'tools' / 'pavas_pp'))
from core.ext.autoencoder.autoencoder import AutoEncoderModule  # noqa: E402
from core.ext.mel_converter import get_mel_converter  # noqa: E402
from precompute_gain_latents import AudioOnly  # noqa: E402

VARIANTS = [(-7, 0), (-4, 0), (4, 0), (7, 0), (0, 20), (0, 40), (0, 80), (0, -15)]
FLOOR = 1e-5


def stft_mag(melc, a):
    n_fft, hop = melc.n_fft, melc.hop_size
    a = F.pad(a.clamp(-1, 1).unsqueeze(1), [(n_fft - hop) // 2] * 2, mode='reflect').squeeze(1)
    s = torch.stft(a, n_fft, hop_length=hop, win_length=melc.win_size, window=melc.hann_window, center=False,
                   pad_mode='reflect', normalized=False, onesided=True, return_complex=True)
    return torch.sqrt(torch.view_as_real(s).pow(2).sum(-1) + 1e-9)          # (B, 513, T)


def to_logmel(melc, mag):
    return torch.log10(torch.clamp(torch.matmul(melc.mel_basis, mag), min=FLOOR))


def pitch_scale(mag, k):
    nf = mag.shape[1]
    src = torch.arange(nf, device=mag.device, dtype=torch.float32) / k
    i0 = src.floor().long().clamp(max=nf - 1); i1 = (i0 + 1).clamp(max=nf - 1); w = (src - i0.float()).view(1, -1, 1)
    out = mag[:, i0] * (1 - w) + mag[:, i1] * w
    return out * (src <= nf - 1).float().view(1, -1, 1)


def time_since_onset(logmel, fps):
    """(B, T) seconds since the last onset (spectral-flux peaks, >= 50 ms apart; clip start counts as one)."""
    flux = F.relu(logmel[:, :, 1:] - logmel[:, :, :-1]).sum(1)                # (B, T-1)
    flux = F.pad(flux, (1, 0))
    thr = flux.mean(1, keepdim=True) + 1.5 * flux.std(1, keepdim=True)
    peak = (flux > thr) & (flux >= F.max_pool1d(flux.unsqueeze(1), 7, 1, 3).squeeze(1))
    peak[:, 0] = True
    T = flux.shape[1]
    idx = torch.arange(T, device=flux.device).expand_as(flux)
    last = torch.cummax(torch.where(peak, idx, torch.zeros_like(idx)), dim=1).values
    return (idx - last).float() / fps


def damp(mag, dt, rate, sr):
    f = torch.linspace(0, sr / 2, mag.shape[1], device=mag.device).clamp(min=100.0)
    att_db = rate * (f / 1000.0).sqrt().view(1, -1, 1) * dt.unsqueeze(1)        # (B, F, T)
    if rate < 0:
        att_db = att_db.clamp(min=-12.0)
    return mag * 10.0 ** (-att_db / 20.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tsv', required=True)
    ap.add_argument('--memmap', required=True)
    ap.add_argument('--video_root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='train')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--offset_db', type=float, default=0.0, help='v11: shift every variant by this level (dB)')
    ap.add_argument('--limit', type=int, default=0, help='debug: first n clips only, writes <out>/check_*.npy')
    a = ap.parse_args()
    ids = pd.read_csv(a.tsv, sep='\t', dtype={'id': str})['id'].tolist()
    cached = TensorDict.load_memmap(a.memmap)['mean']
    assert cached.shape[0] == len(ids), (cached.shape, len(ids))
    if a.limit:
        ids = ids[:a.limit]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    K = len(VARIANTS)
    name = f'{a.split}_timbre_latents.npy' if not a.limit else 'check_timbre_latents.npy'
    lat = np.lib.format.open_memmap(out / name, mode='w+', dtype=np.float16,
                                    shape=(len(ids), K, cached.shape[1], cached.shape[2]))
    ok = np.zeros(len(ids), dtype=bool)
    dev = 'cuda'
    ae = AutoEncoderModule(vae_ckpt_path=str(ROOT / 'ext_weights/v1-16.pth'),
                           vocoder_ckpt_path=str(ROOT / 'ext_weights/best_netG.pt'), mode='16k',
                           need_vae_encoder=True).to(dev).eval()
    melc = get_mel_converter('16k').to(dev)
    sr, fps = melc.sampling_rate, melc.sampling_rate / melc.hop_size
    errs, ref_err = [], []
    loader = DataLoader(AudioOnly(ids, a.video_root, True), batch_size=a.batch, num_workers=a.workers, shuffle=False)
    with torch.inference_mode():
        for n, b in enumerate(loader):
            idx = b['i'].numpy(); good = b['ok'].numpy().astype(bool)
            audio = b['audio'].to(dev)
            mag = stft_mag(melc, audio)
            mel0 = to_logmel(melc, mag)
            ref_err.append(float((mel0 - melc(audio)).abs().max()))             # front end == MelConverter
            z0 = ae.encode(mel0).mean.transpose(1, 2).float().cpu()
            ref = cached[idx].float()
            errs += ((z0 - ref).norm(dim=(1, 2)) / ref.norm(dim=(1, 2)))[torch.from_numpy(good)].tolist()
            dt = time_since_onset(mel0, fps)
            for k, (st, rate) in enumerate(VARIANTS):
                m = mag
                if st:
                    m = pitch_scale(m, 2.0 ** (st / 12.0))
                if rate:
                    m = damp(m, dt, rate, sr)
                zk = ae.encode((to_logmel(melc, m) + a.offset_db / 20.0).clamp(min=math.log10(FLOOR))).mean.transpose(1, 2)
                lat[idx, k] = zk.float().cpu().numpy().astype(np.float16)
            ok[idx] = good
            if n % 20 == 0:
                print(f'{n * a.batch}/{len(ids)}  front-end max|diff| {max(ref_err):.2e}  g0 rel err median '
                      f'{np.median(errs):.4f}  failed {int((~ok[:idx.max() + 1]).sum())}', flush=True)
    lat.flush()
    meta = {'offset_db': a.offset_db, 'variants': VARIANTS, 'cond': [[st / 12.0, rate / 40.0] for st, rate in VARIANTS], 'ids': ids,
            'ok': ok.tolist(), 'g0_rel_err_median': float(np.median(errs)), 'frontend_max_diff': max(ref_err)}
    json.dump(meta, open(out / (f'{a.split}_timbre_meta.json' if not a.limit else 'check_timbre_meta.json'), 'w'))
    print(f'done: {int(ok.sum())}/{len(ids)} ok; g0 rel err median {np.median(errs):.4f}; front end max diff {max(ref_err):.2e}')


if __name__ == '__main__':
    main()
