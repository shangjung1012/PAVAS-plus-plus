"""Feasibility check for physics-consistent gain augmentation in latent space (16k MMAudio VAE).

The training targets are VAE latents of log10 magnitude mels. Scaling the waveform amplitude by g adds
log10(g) = g_dB / 20 to every mel bin (above the 1e-5 floor). To augment a latent we
  decode -> mel, add g_dB/20 (re-clamp at log10(1e-5)), encode -> latent.
This script measures on the val latents:
  1. round-trip fidelity: decode(encode(decode(z))) vs decode(z)   (mel dB error)
  2. gain linearity: requested vs realised level change, in the mel domain and on vocoded waveforms
  3. cost: decode + encode time for a batch of 64
  python tools/pavas_pp/gain_aug_check.py --memmap <mmaudio_cache>/vgg-val [--n 64]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pavas'))
from core.ext.autoencoder.autoencoder import AutoEncoderModule  # noqa: E402

FLOOR = float(np.log10(1e-5))


def to_db(x):
    return 20.0 * x   # log10 magnitude -> dB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--memmap', required=True)
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--gains', type=float, nargs='+', default=[-9, -6, -3, 3, 6, 9])
    a = ap.parse_args()
    dev = 'cuda'
    ae = AutoEncoderModule(vae_ckpt_path=str(ROOT / 'ext_weights/v1-16.pth'),
                           vocoder_ckpt_path=str(ROOT / 'ext_weights/best_netG.pt'),
                           mode='16k', need_vae_encoder=True).to(dev).eval()
    td = TensorDict.load_memmap(a.memmap)
    z = td['mean'][:a.n].to(dev).float()            # (B, T=250, C=20)
    print(f'latents {tuple(z.shape)}')

    with torch.inference_mode():
        mel0 = ae.decode(z.transpose(1, 2))           # (B, 80, Tm)
        active = mel0 > FLOOR + 1.0                   # bins well above the floor (> -80 dB re 1)
        # 1. round trip
        z1 = ae.encode(mel0).mean
        mel1 = ae.decode(z1)
        rt = to_db((mel1 - mel0).abs())
        print(f'[1] round trip: mel |err| mean {rt.mean():.2f} dB, active bins {rt[active].mean():.2f} dB; '
              f'latent |dz|/std(z) {float((z1.transpose(1, 2) - z).abs().mean() / z.std()):.3f}')
        w0 = ae.vocode(mel0).squeeze(1)
        w1 = ae.vocode(mel1).squeeze(1)
        rms = lambda w: 20 * torch.log10(w.pow(2).mean(-1).sqrt() + 1e-8)
        print(f'    vocoded RMS change from round trip: {float((rms(w1) - rms(w0)).mean()):+.2f} '
              f'± {float((rms(w1) - rms(w0)).std()):.2f} dB')
        # 2. gain linearity
        for g in a.gains:
            melg = (mel0 + g / 20.0).clamp(min=FLOOR)
            zg = ae.encode(melg).mean
            melg_rt = ae.decode(zg)
            d_mel = to_db(melg_rt - mel1)[active].mean()          # vs the plain round trip
            wg = ae.vocode(melg_rt).squeeze(1)
            d_wav = rms(wg) - rms(w1)
            err = to_db((melg_rt - melg).abs())[active].mean()
            print(f'[2] gain {g:+5.1f} dB: realised mel {float(d_mel):+6.2f} dB, waveform RMS {float(d_wav.mean()):+6.2f} '
                  f'± {float(d_wav.std()):.2f} dB, |mel - target| {float(err):.2f} dB, '
                  f'clipped {float((wg.abs() > 0.999).float().mean() * 100):.2f}% samples')
        # 3. cost
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(5):
            m = ae.decode(z.transpose(1, 2))
            ae.encode((m + 0.3).clamp(min=FLOOR))
        torch.cuda.synchronize()
        print(f'[3] decode+encode, batch {a.n}: {(time.time() - t) / 5 * 1000:.0f} ms')

    # 4. Runner.gain_augment on these latents with fake physics: levels and velocities move together
    from core.runner import Runner
    fake = type('R', (), {})()
    fake.gain_ae, fake.gain_aug_prob, fake.gain_aug_db = ae, 1.0, (-9.0, 6.0)
    fake.rng = torch.Generator(device=dev).manual_seed(0)
    B = z.shape[0]
    v = torch.rand(B, 3, 64, 4, device=dev) + 0.1
    pres = torch.ones(B, 3, 64, dtype=torch.bool, device=dev)
    pres[:4] = False                                           # no physics -> must not be augmented
    m2, s2, c2, sel = Runner.gain_augment(fake, z, torch.ones_like(z) * 0.1, dict(velocity_f=v, presence_mask=pres))
    # same call inside bf16 autocast, as in Runner.train_pass
    fake.rng = torch.Generator(device=dev).manual_seed(0)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        m3, _, _, sel3 = Runner.gain_augment(fake, z, torch.ones_like(z) * 0.1, dict(velocity_f=v, presence_mask=pres))
    with torch.inference_mode():
        mel_a = ae.decode(m2.transpose(1, 2)); mel_b = ae.decode(m3.transpose(1, 2))
    print(f'[5] bf16 autocast vs fp32 augmented targets: mel |diff| {float(to_db((mel_a - mel_b).abs()).mean()):.2f} dB, '
          f'latent |diff|/std {float((m2 - m3).abs().mean() / z.std()):.3f}')
    with torch.inference_mode():
        lvl = lambda zz: to_db(ae.decode(zz.transpose(1, 2))).clamp(min=-100).mean(dim=(1, 2))
        d_lvl = (lvl(m2) - lvl(z))[sel]
        r = (c2['velocity_f'] / v).flatten(1).mean(1)[sel]
    expect = to_db(torch.log10(r))
    print(f'[4] gain_augment: {int(sel.sum())}/{B} augmented (none of the 4 without physics: {not bool(sel[:4].any())}); '
          f'velocity ratio in dB vs mean mel level change: corr {float(torch.corrcoef(torch.stack([expect, d_lvl]))[0, 1]):.3f}, '
          f'mean |diff| {float((expect - d_lvl).abs().mean()):.2f} dB')


if __name__ == '__main__':
    main()
