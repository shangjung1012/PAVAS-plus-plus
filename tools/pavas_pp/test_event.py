"""CPU sanity checks for the contact-event conditioning (no data needed).

  python tools/pavas_pp/test_event.py --weights <mmaudio_small_16k.pth>

The pretrained weights are needed: a freshly initialised MMAudio zero-initialises the adaLN layers of every
block, so no conditioning reaches its output.

1. event tracks: sub-frame contact split, hold until the next event, ids
2. train/gh_b1 builds plain MMAudio (no new tensors); train/gh_event only adds event_enc.*
3. zero-init: the event model's output equals the no-event output at initialisation
4. after perturbing the output layer the events change the flow; event_null_mask / object_null_mask switch them off;
   moving a contact moves the change in time; gradients reach every event parameter
5. modes: contact ignores material ids, clip_material ignores timing
6. event_enc.* is in the physics LR group; split guidance with w_event == w equals joint CFG
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pavas'))
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from core.data.event_tracks import MAT_UNKNOWN, build_event_tracks, material_id  # noqa: E402
from core.model.networks import get_my_mmaudio  # noqa: E402
from core.model.utils.parameter_groups import PHYS_PARAM_RE, get_parameter_groups  # noqa: E402


def cfg_of(name, *ov):
    with initialize_config_dir(str(ROOT / 'configs'), version_base=None):
        cfg = compose(config_name=name, overrides=list(ov))
    return OmegaConf.to_container(cfg.object_cond, resolve=True), cfg


def batch(tracks):
    return {k: torch.stack([t[k] for t in tracks]) for k in tracks[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    a_ = ap.parse_args()
    sd = torch.load(a_.weights, map_location='cpu', weights_only=True)
    torch.manual_seed(0)
    # 1 ---------------------------------------------------------------------------------------
    tr = build_event_tracks([[1.0, 'metal', 'hit', 'static'], [1.5, 'wood', 'scratch', 'x'], [6.0, 'None', 'None', 'None']])
    c, a, m = tr['ev_contact'], tr['ev_action'], tr['ev_material']
    assert c.shape == (250,) and abs(float(c.sum()) - 3) < 1e-5
    x = 1.0 * 31.25 - 0.5
    assert abs(float(c[30]) - (1 - (x - 30))) < 1e-5 and abs(float(c[31]) - (x - 30)) < 1e-5
    assert int(m[31]) == material_id('metal') and int(m[45]) == material_id('metal') and int(m[46]) == material_id('wood')
    assert int(a[31]) == 1 and int(a[47]) == 2 and int(m[30]) == 0
    assert int(m[46 + 31]) == 0 and int(m[187]) == MAT_UNKNOWN and int(a[187]) == 3
    print('[1] event tracks OK: contact mass', float(c.sum()), 'material frames', int((m > 0).sum()))

    # 2 ---------------------------------------------------------------------------------------
    oc_b, cfg_b = cfg_of('train/gh_b1')
    oc_e, cfg_e = cfg_of('train/gh_event')
    assert not cfg_b.use_delta_mod and cfg_e.phys_lr_mult == 10.0 and oc_e['event']['enable']
    plain = get_my_mmaudio('small_16k')
    base = get_my_mmaudio('small_16k', object_cond_cfg=oc_b, use_delta_mod=False)
    net = get_my_mmaudio('small_16k', object_cond_cfg=oc_e, use_delta_mod=False)
    kb, kn = set(base.state_dict()), set(net.state_dict())
    new = sorted(kn - kb)
    extra_vs_plain = sorted(kb - set(plain.state_dict()))
    print(f'[2] gh_b1 vs plain MMAudio: {len(extra_vs_plain)} extra tensors {extra_vs_plain[:6]}; '
          f'gh_event adds {len(new)}: {new}')
    assert kb <= kn and all(k.startswith('event_enc.') for k in new) and new
    base.load_weights(sd); net.load_weights(sd)
    base.eval(); net.eval()

    # 3 ---------------------------------------------------------------------------------------
    g = torch.Generator().manual_seed(0)
    B = 2
    clip = torch.randn(B, net._clip_seq_len, 1024, generator=g)
    sync = torch.randn(B, net._sync_seq_len, 768, generator=g)
    text = torch.randn(B, net._text_seq_len, 1024, generator=g)
    xt = torch.randn(B, net.latent_seq_len, net.latent_dim, generator=g)
    t = torch.rand(B, generator=g)
    ev = batch([build_event_tracks([[2.0, 'metal', 'hit', 's'], [5.0, 'wood', 'hit', 's']]),
                build_event_tracks([[3.0, 'cloth', 'scratch', 's']])])
    with torch.no_grad():
        o_base = base(xt, clip, sync, text, t)
        o_ev = net(xt, clip, sync, text, t, **ev)
    d0 = float((o_base - o_ev).abs().max())
    print(f'[3] zero-init: max|event model - base| = {d0:.2e}')
    assert d0 < 1e-5

    # 4 ---------------------------------------------------------------------------------------
    with torch.no_grad():
        net.event_enc.out.weight.normal_(std=0.05)
        o1 = net(xt, clip, sync, text, t, **ev)
        o_null = net(xt, clip, sync, text, t, **ev, event_null_mask=torch.tensor([True, False]))
        o_obj = net(xt, clip, sync, text, t, **ev, object_null_mask=torch.ones(B, dtype=torch.bool))
        ev2 = batch([build_event_tracks([[2.0, 'metal', 'hit', 's'], [6.5, 'wood', 'hit', 's']]),
                     build_event_tracks([[3.0, 'cloth', 'scratch', 's']])])
        o2 = net(xt, clip, sync, text, t, **ev2)
    assert float((o1 - o_base).abs().mean()) > 1e-4
    assert float((o_null[0] - o_base[0]).abs().max()) < 1e-5 and float((o_null[1] - o1[1]).abs().max()) < 1e-5
    assert float((o_obj - o_base).abs().max()) < 1e-5
    diff_t = (o2[0] - o1[0]).abs().mean(-1)            # per latent frame
    fr = lambda s: int(s * 31.25)
    near = float(diff_t[fr(4.5):fr(7.5)].mean()); far = float(diff_t[:fr(1.0)].mean())
    print(f'[4] events change the flow by {float((o1 - o_base).abs().mean()):.3e}; null masks OK; moving a contact '
          f'5.0 -> 6.5 s changes frames near it {near:.3e} vs far from it {far:.3e}; sample 1 unchanged '
          f'{float((o2[1] - o1[1]).abs().max()):.1e}')
    assert near > 3 * far
    net.train()
    out = net(xt, clip, sync, text, t, **ev)
    out.pow(2).mean().backward()
    for n_, p in net.named_parameters():
        if n_.startswith('event_enc.'):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, n_
    print('    gradients reach every event_enc parameter')
    net.eval()

    # 5 ---------------------------------------------------------------------------------------
    for mode in ('contact', 'clip_material'):
        oc_m, _ = cfg_of('train/gh_event', f'object_cond.event.mode={mode}')
        nm = get_my_mmaudio('small_16k', object_cond_cfg=oc_m, use_delta_mod=False).eval()
        with torch.no_grad():
            nm.load_weights(sd)
            nm.event_enc.out.weight.normal_(std=0.05)
            r = nm(xt, clip, sync, text, t, **ev)
            swapped = dict(ev); swapped['ev_material'] = torch.where(ev['ev_material'] > 0, torch.full_like(ev['ev_material'], material_id('glass')), ev['ev_material'])
            r_mat = nm(xt, clip, sync, text, t, **swapped)
            r_time = nm(xt, clip, sync, text, t, **ev2)
        dm, dt = float((r_mat - r).abs().max()), float((r_time[0] - r[0]).abs().max())
        print(f'[5] mode={mode}: material swap changes output by {dm:.2e}, moving a contact by {dt:.2e}')
        assert (dm < 1e-5 and dt > 1e-5) if mode == 'contact' else (dm > 1e-5 and dt < 1e-5)
    cm = net.event_enc.clip_material(torch.tensor([[0, 0, 5, 5, 3, 18, 18, 18], [0, 18, 18, 0, 0, 0, 0, 0]]))
    assert cm.tolist() == [5, MAT_UNKNOWN]

    # 6 ---------------------------------------------------------------------------------------
    groups = get_parameter_groups(net, cfg_e)
    names = {id(p): n for n, p in net.named_parameters()}
    lrs = {}
    for gr in groups:
        for p in gr['params']:
            lrs[names[id(p)]] = gr['lr']
    ev_lr = {lrs[n] for n in lrs if n.startswith('event_enc.')}
    other = {lrs[n] for n in lrs if not PHYS_PARAM_RE.search(n)}
    print(f'[6] lr: event_enc {ev_lr}, backbone {other}')
    assert ev_lr == {cfg_e.learning_rate * 10} and other == {cfg_e.learning_rate}
    with torch.no_grad():
        pc = net.preprocess_conditions(clip, sync, text, cond=ev)
        pn = net.preprocess_conditions(clip, sync, text, cond=ev, object_null_mask=torch.ones(B, dtype=torch.bool))
        empty = net.get_empty_conditions(B)
        joint = net.ode_wrapper(t[0], xt, pc, empty, 4.5)
        split = net.ode_wrapper(t[0], xt, pc, empty, 4.5, noobj_conditions=pn, phys_cfg_strength=4.5)
        strong = net.ode_wrapper(t[0], xt, pc, empty, 4.5, noobj_conditions=pn, phys_cfg_strength=9.0)
    print(f'    split guidance (w_event = w) vs joint: {float((joint - split).abs().max()):.2e}; '
          f'w_event = 9 changes the flow by {float((strong - joint).abs().mean()):.3e}')
    assert float((joint - split).abs().max()) < 1e-4
    print('ALL OK')


if __name__ == '__main__':
    main()
