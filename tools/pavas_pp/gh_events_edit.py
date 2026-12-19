"""Counterfactual edits of a Greatest Hits events file (gh_prepare.py) for controllability tests.

  --material M        every labelled or unlabelled event gets material M
  --action A          every event gets action A (hit | scratch)
  --shift S           all contact times move by S seconds (events leaving [0, 8) are dropped)
  --keep_every K      keep every K-th event (thin out the contacts)
  --contacts FILE     replace the times by predicted contacts {clip: [t, ...]}; each predicted contact takes
                      the material/action of the nearest annotated event (or 'None' with --no_labels)

  python gh_events_edit.py --src gh-test-events.json --out gh-test-events-metal.json --material metal
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--material', default=None)
ap.add_argument('--action', default=None)
ap.add_argument('--shift', type=float, default=0.0)
ap.add_argument('--keep_every', type=int, default=1)
ap.add_argument('--contacts', default=None)
ap.add_argument('--no_labels', action='store_true')
a = ap.parse_args()
src = json.load(open(a.src))
pred = json.load(open(a.contacts)) if a.contacts else None
out, n0, n1 = {}, 0, 0
for cid, rec in src.items():
    ev = [list(e) for e in rec['events']]
    n0 += len(ev)
    if pred is not None:
        new = []
        for t in sorted(pred.get(cid, [])):
            near = min(ev, key=lambda e: abs(e[0] - t)) if ev and not a.no_labels else [t, 'None', 'None', 'None']
            new.append([float(t), near[1], near[2], near[3]])
        ev = new
    ev = ev[::a.keep_every]
    for e in ev:
        e[0] = round(e[0] + a.shift, 4)
        if a.material:
            e[1] = a.material
        if a.action:
            e[2] = a.action
    ev = [e for e in ev if 0.0 <= e[0] < 8.0]
    n1 += len(ev)
    out[cid] = dict(rec, events=ev)
json.dump(out, open(a.out, 'w'))
print(f'{a.out}: {len(out)} clips, {n0} -> {n1} events')
