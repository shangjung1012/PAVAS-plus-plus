"""CPU sanity checks for the PAVAS++ changes (no GPU needed).

  python tools/pavas_pp/test_pavaspp.py --ppe_root <ppe_root> --tsv <mmaudio_cache>/vgg-val.tsv \
      [--baseline_ckpt <run>/pavas_impact20_last.pth]

1. vector-velocity loading vs. the scalar PAVAS loader on real PPE outputs
2. collate keeps 4 velocity channels
3. PAVAS config builds the unchanged PAVAS model (same state_dict keys/shapes as a baseline checkpoint)
4. PAVAS++ model: forward/backward finite, impulse/direction modules receive gradients,
   object dropout replaces the impulse feature with its empty token
5. split guidance with phys_cfg_strength == cfg_strength equals the joint CFG
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pavas'))
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from core.data.object_conditions import (SampleObjectInputs, build_vggsound_val_inputs_all_prompts,  # noqa: E402
                                         collate_object_inputs)
from core.model.networks import get_my_mmaudio  # noqa: E402


def load(vid, ppe, mode):
    return build_vggsound_val_inputs_all_prompts(vid, mass_root=f'{ppe}/mass', velocity_root=f'{ppe}/velocity',
                                                 seg_root=f'{ppe}/segmentation', tv=64, enable_patch_attn=False,
                                                 velocity_mode=mode)


def oc_cfg(name):
    with initialize_config_dir(str(ROOT / 'configs'), version_base=None):
        cfg = compose(config_name=name, overrides=['feat_root=/x', 'ppe_root=/x', 'gt_root=/x'])
    return OmegaConf.to_container(cfg.object_cond, resolve=True), cfg


def fake_inputs(net, objs, B=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    O, T = objs.velocity_f.shape[1], objs.velocity_f.shape[2]
    clip = torch.randn(B, net._clip_seq_len, 1024, generator=g)
    sync = torch.randn(B, net._sync_seq_len, 768, generator=g)
    text = torch.randn(B, net._text_seq_len, 1024, generator=g)
    attn = (torch.rand(B, O, T, 196, generator=g) > 0.8).float()
    cond = dict(clip_patches=torch.randn(B, T, 14, 14, 768, generator=g), obj_patch_attn=attn,
                presence_mask=objs.presence, mass_f=objs.mass_f, velocity_f=objs.velocity_f,
                velocity_missing=objs.velocity_missing, obj_empty_mask=objs.empty_mask)
    x = torch.randn(B, net.latent_seq_len, net.latent_dim, generator=g)
    t = torch.rand(B, generator=g)
    return clip, sync, text, cond, x, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ppe_root', required=True)
    ap.add_argument('--tsv', required=True)
    ap.add_argument('--baseline_ckpt', default=None)
    a = ap.parse_args()
    torch.manual_seed(0)

    # 1. loader ------------------------------------------------------------------------------
    ids = [l.split('\t')[0] for l in open(a.tsv).read().splitlines()[1:]]
    pairs = []
    for vid in ids:
        s, v = load(vid, a.ppe_root, 'scalar'), load(vid, a.ppe_root, 'vector')
        if s.velocity_f is not None and v.velocity_f is not None and s.velocity_f.shape[0] > 0:
            pairs.append((vid, s, v))
        if len(pairs) >= 40:
            break
    assert pairs, 'no clips with velocity found'
    raw, smo, pres_diff = [], [], 0
    for vid, s, v in pairs:
        assert v.velocity_f.shape[:2] == s.velocity_f.shape[:2] and v.velocity_f.shape[-1] == 4, vid
        assert s.velocity_f.shape[-1] == 1
        pres_diff += int((s.presence != v.presence).sum())
        m = v.presence
        raw.append(s.velocity_f[..., 0][m]); smo.append(v.velocity_f[..., 0][m])
        assert torch.all(v.velocity_f[~m] == 0), f'{vid}: nonzero velocity on absent frames'
        assert torch.allclose(v.velocity_f[..., 0], v.velocity_f[..., 1:4].norm(dim=-1), atol=1e-5)
    raw, smo = torch.cat(raw).numpy(), torch.cat(smo).numpy()
    print(f'[1] {len(pairs)} clips, {raw.size} present frames, presence differs on {pres_diff} frames; '
          f'speed raw mean {raw.mean():.3f} / smoothed {smo.mean():.3f}, corr {np.corrcoef(raw, smo)[0, 1]:.3f}')

    # 2. collate -----------------------------------------------------------------------------
    smp = [SampleObjectInputs(velocity_f=v.velocity_f, mass_f=v.mass_f, presence=v.presence,
                              label_ids=v.label_ids, prompt_ids=v.prompt_ids, velocity_missing=v.velocity_missing)
           for _, _, v in pairs[:2]]
    objs = collate_object_inputs(smp)
    assert objs.velocity_f.shape[-1] == 4, objs.velocity_f.shape
    print(f'[2] collated velocity_f {tuple(objs.velocity_f.shape)}, mass_f {tuple(objs.mass_f.shape)}')

    # 3. PAVAS config -> unchanged model -----------------------------------------------------
    oc_base, cfg_base = oc_cfg('train/pavas_impact20')
    base = get_my_mmaudio('small_16k', object_cond_cfg=oc_base, use_delta_mod=cfg_base.use_delta_mod)
    if a.baseline_ckpt:
        sd = torch.load(a.baseline_ckpt, map_location='cpu', weights_only=True)
        msd = base.state_dict()
        miss = sorted(set(msd) - set(sd)); extra = sorted(set(sd) - set(msd))
        bad = [k for k in set(msd) & set(sd) if msd[k].shape != sd[k].shape]
        print(f'[3] baseline ckpt: {len(sd)} keys; model-only {miss[:5]} ckpt-only {extra[:5]} shape-mismatch {bad[:5]}')
        assert not bad and not extra and all(k in ('t_embed.freqs', 'latent_rot', 'clip_rot') for k in miss)
        base.load_weights(sd)
    else:
        print('[3] (no baseline ckpt given)')

    # 4. PAVAS++ model ------------------------------------------------------------------------
    oc_pp, cfg_pp = oc_cfg('train/pavaspp_impact20')
    assert cfg_pp.object_velocity_mode == 'vector' and oc_pp['impulse']['enable']
    net = get_my_mmaudio('small_16k', object_cond_cfg=oc_pp, use_delta_mod=cfg_pp.use_delta_mod)
    new = sorted(set(net.state_dict()) - set(base.state_dict()))
    print(f'[4] PAVAS++ adds {len(new)} tensors, e.g. {new[:4]} ... ; params '
          f'{sum(p.numel() for p in base.parameters()) / 1e6:.2f}M -> {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M')
    assert not (set(base.state_dict()) - set(net.state_dict()))
    # A fresh MMAudio has a zero-initialised output layer (no gradient reaches anything inside):
    # start from the baseline weights like training does, else randomise the output layer.
    if a.baseline_ckpt:
        net.load_weights(sd)
    else:
        with torch.no_grad():
            net.final_layer.conv.weight.normal_(std=0.02)
            net.final_layer.adaLN_modulation[-1].weight.normal_(std=0.02)
    # make the zero-initialised PAVAS++ parts non-trivial so gradients reach every new module
    with torch.no_grad():
        net.vel_dir_proj.weight.normal_(std=0.02)
        for blk in list(net.fused_blocks) + [b.latent_block for b in net.joint_blocks]:
            blk.adaLN_modulation_j.proj[-1].weight.normal_(std=0.02)
    clip, sync, text, cond, x, t = fake_inputs(net, objs)
    J, valid = net.impulse_raw(cond['velocity_f'], cond['mass_f'], cond['presence_mask'])
    print(f'    impulse J: valid frames {int(valid.sum())}, max {float(J.max()):.3f} kg*m/s, '
          f'log1p mean {float(torch.log1p(J[valid]).mean()):.3f}')
    pc = net.preprocess_conditions(clip, sync, text, cond=cond)
    assert pc.obj_frame_imp is not None and pc.obj_frame_imp.shape == pc.obj_frame_vel.shape
    out = net.predict_flow(x, t, pc)
    assert out.shape == x.shape and torch.isfinite(out).all()
    out.pow(2).mean().backward()
    named = dict(net.named_parameters())
    for name in ['velocity_embed.proj.0.weight', 'vel_to_affine.weight', 'mass_embed.proj.0.weight',
                 'fused_blocks.0.adaLN_modulation_v.proj.3.weight', 'fused_blocks.0.alpha_v']:
        gr = named[name].grad
        print(f'    grad |{name}| = {None if gr is None else float(gr.abs().sum()):.3e}, '
              f'param |.| = {float(named[name].abs().sum()):.3e}')
    for name in ['vel_dir_proj.weight', 'impulse_embed.proj.0.weight', 'imp_to_affine.weight',
                 'fused_blocks.0.alpha_j', 'joint_blocks.0.latent_block.adaLN_modulation_j.proj.3.weight']:
        gr = dict(net.named_parameters())[name].grad
        assert gr is not None and torch.isfinite(gr).all() and gr.abs().sum() > 0, name
    print('    forward/backward OK, gradients reach direction/impulse modules and alpha_j')
    with torch.no_grad():
        pn = net.preprocess_conditions(clip, sync, text, cond=cond, object_null_mask=torch.ones(2, dtype=torch.bool))
        assert torch.allclose(pn.obj_frame_imp, net.empty_obj_frame_imp.expand_as(pn.obj_frame_imp))
    print('    object dropout -> empty impulse token OK')

    # 5. split guidance ----------------------------------------------------------------------
    net.eval()
    with torch.no_grad():
        empty = net.get_empty_conditions(2)
        joint = net.ode_wrapper(t[0], x, pc, empty, 4.5)
        split = net.ode_wrapper(t[0], x, pc, empty, 4.5, noobj_conditions=pn, phys_cfg_strength=4.5)
        stronger = net.ode_wrapper(t[0], x, pc, empty, 4.5, noobj_conditions=pn, phys_cfg_strength=8.0)
    err = float((joint - split).abs().max())
    print(f'[5] split(w_phys=w) vs joint max|diff| = {err:.2e}; w_phys=8 changes output by '
          f'{float((stronger - joint).abs().mean()):.3e}')
    assert err < 1e-4
    # 6. v2 recipe: physics LR group + transient-weighted loss ---------------------------------
    from core.model.utils.parameter_groups import get_parameter_groups
    from core.model.flow_matching import FlowMatching
    from core.runner import Runner
    for name in ['train/pavas2_impact20', 'train/pavaspp2_impact20']:
        oc2, cfg2 = oc_cfg(name)
        net2 = get_my_mmaudio('small_16k', object_cond_cfg=oc2, use_delta_mod=cfg2.use_delta_mod)
        groups = get_parameter_groups(net2, cfg2)
        names = {id(p): n for n, p in net2.named_parameters()}
        phys = [names[id(p)] for g in groups[1:] for p in g['params']]
        nphys = sum(p.numel() for g in groups[1:] for p in g['params'])
        assert len(groups) == 3 and groups[1]['lr'] == cfg2.learning_rate * cfg2.phys_lr_mult
        ntrain = len([p for p in net2.parameters() if p.requires_grad])
        assert sum(len(g['params']) for g in groups) == ntrain, (sum(len(g['params']) for g in groups), ntrain, len(list(net2.parameters())))
        assert not any(n.startswith(('joint_blocks.0.latent_block.attn', 'audio_input_proj', 'final_layer')) for n in phys)
        print(f'[6] {name}: {len(phys)} physics tensors ({nphys / 1e6:.1f}M) at lr x{cfg2.phys_lr_mult}, '
              f'no-decay {[names[id(p)] for p in groups[2]["params"]][:4]} ...; transient_loss_weight {cfg2.transient_loss_weight}')
    fake = type('R', (), {})(); fake.fm = FlowMatching(); B, N, C = 3, 250, 20
    pv, x0, x1 = torch.randn(B, N, C), torch.randn(B, N, C), torch.randn(B, N, C)
    fake.transient_loss_weight = 0.0
    l0 = Runner.transient_weighted_loss(fake, pv, x0, x1)
    assert torch.allclose(l0, fake.fm.loss(pv, x0, x1), atol=1e-6)
    fake.transient_loss_weight = 1.0
    x1[:, 100] += 10.0   # a transient at frame 100
    err = (pv - x1 + x0).pow(2).mean(-1)
    l1 = Runner.transient_weighted_loss(fake, pv, x0, x1)
    print(f'    transient loss: beta=0 equals FM loss; beta=1 weighted {l1.mean():.3f} vs plain {err.mean():.3f}, '
          f'frame-100 error weight share {float(err[:, 100].mean() / err.mean()):.2f}x')
    # 7. v2 Δ-modulation zero init: physics has no effect at init, but gradients reach the Δ outputs
    oc3, cfg3 = oc_cfg('train/pavaspp2_impact20')
    net3 = get_my_mmaudio('small_16k', object_cond_cfg=oc3, use_delta_mod=cfg3.use_delta_mod)
    with torch.no_grad():
        net3.final_layer.conv.weight.normal_(std=0.02)
        net3.final_layer.adaLN_modulation[-1].weight.normal_(std=0.02)
    clip, sync, text, cond, x, t = fake_inputs(net3, objs)
    pc3 = net3.preprocess_conditions(clip, sync, text, cond=cond)
    pn3 = net3.preprocess_conditions(clip, sync, text, cond=cond, object_null_mask=torch.ones(2, dtype=torch.bool))
    o_c, o_n = net3.predict_flow(x, t, pc3), net3.predict_flow(x, t, pn3)
    d0 = float((o_c - o_n).abs().max())
    o_c.pow(2).mean().backward()
    g = net3.fused_blocks[0].adaLN_modulation_j.proj[-1].weight.grad
    a = float(net3.fused_blocks[0].alpha_m)
    print(f'[7] v2 init: alpha {a}, |out(phys) - out(no phys)| = {d0:.2e}, grad |Δ_j out| = {float(g.abs().sum()):.3e}')
    assert d0 < 1e-5 and a == 1.0 and g.abs().sum() > 0
    # 8. v4 level path: zero effect at init; a velocity scale g shifts the speed feature by log g
    oc4, cfg4 = oc_cfg('train/pavaspp4_impact20')
    net4 = get_my_mmaudio('small_16k', object_cond_cfg=oc4, use_delta_mod=cfg4.use_delta_mod)
    assert net4.level_proj is not None and float(net4.level_proj.weight.abs().sum()) == 0
    clip, sync, text, cond, x, t = fake_inputs(net4, objs)
    lv1 = net4._level_features(cond)
    net4.oc_scale_vel = 2.0
    lv2 = net4._level_features(cond)
    net4.oc_scale_vel = 1.0
    on = lv1[..., 2] > 0
    sh = (lv2[..., 0] - lv1[..., 0])[on]
    big = (lv1[..., 0][on] > 0.5)
    print(f'[8] v4 level features {tuple(lv1.shape)}: present frames {int(on.sum())}; x2 speed shifts log-speed by '
          f'{float(sh[big].mean()):.3f} (log 2 = {float(np.log(2)):.3f}) on fast frames; null mask zeroes it: '
          f'{bool((net4.preprocess_conditions(clip, sync, text, cond=cond, object_null_mask=torch.ones(2, dtype=torch.bool)).obj_level == 0).all())}')
    assert abs(float(sh[big].mean()) - float(np.log(2))) < 0.05
    print('ALL OK')


if __name__ == '__main__':
    main()
