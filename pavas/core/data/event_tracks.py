"""Event tracks for Greatest Hits clips: when the stick touches something, how, and what it touches.

A clip's annotated events [[t, material, action, reaction], ...] (tools/pavas_pp/gh_prepare.py) become three
tracks at the audio-latent rate (250 frames / 8 s = 31.25 fps), so they add directly to the frame-wise
conditioning of the transformer:
  ev_contact   float (N,)  1 at the contact time, split linearly between the two nearest frame centres
                           (keeps sub-frame timing; several close events add up)
  ev_action    long  (N,)  0 none | 1 hit | 2 scratch | 3 unknown
  ev_material  long  (N,)  0 none | 1..17 material | 18 unknown
Action and material are held from the contact until the next event, at most `hold_s` seconds: the sound of
a hit rings after the contact and belongs to that material.
"""
import math

import torch

MATERIALS = ['carpet', 'ceramic', 'cloth', 'dirt', 'drywall', 'glass', 'grass', 'gravel', 'leaf', 'metal',
             'paper', 'plastic', 'plastic-bag', 'rock', 'tile', 'water', 'wood']
ACTIONS = ['hit', 'scratch']
MAT_NONE, MAT_UNKNOWN = 0, len(MATERIALS) + 1
ACT_NONE, ACT_UNKNOWN = 0, len(ACTIONS) + 1
NUM_MATERIAL_IDS, NUM_ACTION_IDS = MAT_UNKNOWN + 1, ACT_UNKNOWN + 1
_MAT = {m: i + 1 for i, m in enumerate(MATERIALS)}
_ACT = {a: i + 1 for i, a in enumerate(ACTIONS)}


def material_id(name) -> int:
    return _MAT.get(name, MAT_UNKNOWN)


def action_id(name) -> int:
    return _ACT.get(name, ACT_UNKNOWN)


def build_event_tracks(events, n: int = 250, dur: float = 8.0, hold_s: float = 1.0, jitter_s: float = 0.0,
                       generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
    contact = torch.zeros(n, dtype=torch.float32)
    action = torch.zeros(n, dtype=torch.long)
    material = torch.zeros(n, dtype=torch.long)
    ev = []
    for e in events or []:
        t = float(e[0])
        if jitter_s > 0:
            t += float(torch.randn((), generator=generator)) * jitter_s
        if 0.0 <= t < dur:
            ev.append((t, e[1] if len(e) > 1 else 'None', e[2] if len(e) > 2 else 'None'))
    ev.sort()
    fps = n / dur
    hold = max(1, int(round(hold_s * fps)))
    for k, (t, m, a) in enumerate(ev):
        x = t * fps - 0.5                      # position in units of frame centres
        i = math.floor(x)
        w = x - i
        if 0 <= i < n:
            contact[i] += 1.0 - w
        if 0 <= i + 1 < n:
            contact[i + 1] += w
        i0 = min(n - 1, int(t * fps))
        end = min(n, i0 + hold)
        if k + 1 < len(ev):
            end = min(end, max(i0 + 1, int(ev[k + 1][0] * fps)))
        action[i0:end] = action_id(a)
        material[i0:end] = material_id(m)
    return {'ev_contact': contact, 'ev_action': action, 'ev_material': material}
