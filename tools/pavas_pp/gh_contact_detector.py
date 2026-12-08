"""Video contact detector for Greatest Hits: when does the stick touch something?

Trained on the GH train windows (gh_prepare.py --split all) from the cached MMAudio visual features
(Synchformer 24 fps and/or CLIP 8 fps, upsampled to 24 fps and concatenated). A small temporal conv net predicts
a per-frame contact probability; peaks above a threshold (chosen on val) are the predicted contacts. The
predicted contacts are written in the same form as gh-<split>-hits.json, so gh_events_edit.py --contacts can
turn them into event tracks for the event-conditioned model (and the retrieval baseline).

  python gh_contact_detector.py --cache <dir with vgg-gh-{train,val,test}/ and .tsv> --pp <gh prep dir> \
      --feat sync+clip --out_dir <dir>
Writes <out_dir>/contacts-{val,test}.json, detector.pt, metrics.json (F1 at +-50 / +-100 ms vs annotations).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DUR, FPS = 8.0, 24.0
T = int(DUR * FPS)


def load_feats(cache, split, feat):
    """(N, T, sum of dims) and the per-stream dims (CLIP 8 fps is repeated to 24 fps)."""
    meta = json.load(open(cache / f'vgg-gh-{split}' / 'meta.json'))
    out = []
    for f in feat.split('+'):
        key = f'{f}_features'
        x = np.memmap(cache / f'vgg-gh-{split}' / f'{key}.memmap', dtype=np.float32, mode='r',
                      shape=tuple(meta[key]['shape']))
        x = torch.from_numpy(np.ascontiguousarray(x))
        if x.shape[1] != T:   # CLIP 8 fps -> 24 fps
            x = F.interpolate(x.transpose(1, 2), size=T, mode='nearest').transpose(1, 2)
        out.append(x)
    ids = [l.split('\t')[0] for l in open(cache / f'vgg-gh-{split}.tsv').read().strip().split('\n')[1:]]
    return torch.cat(out, -1), ids, [x.shape[-1] for x in out]


def targets(ids, events, sigma_frames=0.7):
    y = torch.zeros(len(ids), T)
    tt = (torch.arange(T) + 0.5) / FPS
    for i, c in enumerate(ids):
        for e in events.get(c, {}).get('events', []):
            y[i] = torch.maximum(y[i], torch.exp(-0.5 * ((tt - e[0]) * FPS / sigma_frames) ** 2))
    return y


class Net(nn.Module):
    """Per-stream LayerNorm + projection (summed), then a residual dilated temporal conv stack."""

    def __init__(self, dims, h=384, p=0.2):
        super().__init__()
        self.dims = list(dims)
        self.ln = nn.ModuleList([nn.LayerNorm(d) for d in self.dims])
        self.proj = nn.ModuleList([nn.Linear(d, h) for d in self.dims])
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(h, h, 5, padding=2 * r, dilation=r), nn.GELU(),
                                                   nn.Dropout(p)) for r in (1, 2, 4, 1)])
        self.out = nn.Conv1d(h, 1, 1)

    def forward(self, x):
        xs = torch.split(x, self.dims, -1)
        x = sum(pj(ln(xi)) for xi, ln, pj in zip(xs, self.ln, self.proj)).transpose(1, 2)
        for b in self.blocks:
            x = x + b(x)
        return self.out(x).squeeze(1)


def peaks(p, thr, mind_s=0.1):
    tt = (np.arange(len(p)) + 0.5) / FPS
    out = []
    for j in range(len(p)):
        lo, hi = p[j - 1] if j > 0 else -1, p[j + 1] if j + 1 < len(p) else -1
        if p[j] >= thr and p[j] >= lo and p[j] > hi:
            # sub-frame refinement: parabola through the three samples
            if 0 < j < len(p) - 1:
                den = lo - 2 * p[j] + hi
                off = 0.5 * (lo - hi) / den if den < 0 else 0.0
            else:
                off = 0.0
            t = float(tt[j] + off / FPS)
            if out and t - out[-1][0] < mind_s:
                if p[j] > out[-1][1]:
                    out[-1] = (t, float(p[j]))
                continue
            out.append((t, float(p[j])))
    return [t for t, _ in out]


def f1(pred, gt, tol):
    pairs = sorted((abs(p - g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt) if abs(p - g) <= tol)
    ui, uj, tp = set(), set(), 0
    for _, i, j in pairs:
        if i not in ui and j not in uj:
            ui.add(i); uj.add(j); tp += 1
    return tp, len(pred), len(gt)


def score(pred, gt_events, ids, tol):
    tp = npred = ngt = 0
    for c in ids:
        a, b, g = f1(pred[c], [e[0] for e in gt_events[c]['events']], tol)
        tp += a; npred += b; ngt += g
    P, R = tp / max(1, npred), tp / max(1, ngt)
    return {'f1': 2 * P * R / max(1e-9, P + R), 'precision': P, 'recall': R}


def train_one(xtr, ytr, dims, a, dev):
    net = Net(dims).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=a.steps, pct_start=0.05)
    pw = torch.tensor(float((1 - ytr).sum() / ytr.sum())).clamp(max=20).to(dev)
    for it in range(a.steps):
        idx = torch.randint(0, len(xtr), (a.bs,), device=dev)
        shift = int(torch.randint(-12, 13, ()))          # temporal-shift augmentation (+-0.5 s)
        x, y = torch.roll(xtr[idx], shift, 1), torch.roll(ytr[idx], shift, 1)
        loss = F.binary_cross_entropy_with_logits(net(x), y, pos_weight=pw)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (it + 1) % 2000 == 0:
            print(f'it {it + 1} loss {loss.item():.4f}', flush=True)
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--pp', required=True)
    ap.add_argument('--feat', default='sync+clip')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ensemble', type=int, default=1, help='average the probabilities of this many seeds')
    ap.add_argument('--kfold', type=int, default=0,
                    help='also write cross-fitted train predictions: K folds by video, each predicted by a detector '
                         'trained on the other folds (training inputs with realistic detector errors)')
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    cache, pp, out = Path(a.cache), Path(a.pp), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ev = {s: json.load(open(pp / f'gh-{s}-events.json')) for s in ('train', 'val', 'test')}
    dev = 'cuda'
    X, ids = {}, {}
    for s in ('train', 'val', 'test'):
        X[s], ids[s], dims = load_feats(cache, s, a.feat)
        print(s, tuple(X[s].shape), flush=True)
    ytr = targets(ids['train'], ev['train']).to(dev)
    xtr = X['train'].to(dev)
    prob = {'val': 0, 'test': 0}
    for k in range(a.ensemble):
        torch.manual_seed(a.seed + k)
        net = train_one(xtr, ytr, dims, a, dev)
        with torch.no_grad():
            for s in ('val', 'test'):
                prob[s] = prob[s] + torch.sigmoid(net(X[s].to(dev))).cpu().numpy() / a.ensemble
    if a.kfold > 1:
        vid = [c.rsplit('_', 1)[0] for c in ids['train']]
        uv = sorted(set(vid))
        rng = np.random.RandomState(a.seed)
        fold_of = {v: i % a.kfold for i, v in enumerate(rng.permutation(uv))}
        fold = torch.tensor([fold_of[v] for v in vid])
        ptr = np.zeros((len(vid), T), np.float32)
        for f in range(a.kfold):
            tr, te = (fold != f).nonzero().squeeze(1), (fold == f).nonzero().squeeze(1)
            for k in range(a.ensemble):
                torch.manual_seed(a.seed + 100 * (f + 1) + k)
                net_f = train_one(xtr[tr.to(dev)], ytr[tr.to(dev)], dims, a, dev)
                with torch.no_grad():
                    ptr[te.numpy()] += torch.sigmoid(net_f(xtr[te.to(dev)])).cpu().numpy() / a.ensemble
            print(f'fold {f}: {len(te)} train clips predicted', flush=True)
        prob['train'] = ptr
    np.savez_compressed(out / 'probs.npz', **{f'{s}__{c}': p for s in prob for c, p in zip(ids[s], prob[s])})
    # threshold on val (41 clips) only
    best = max((score({c: peaks(p, th) for c, p in zip(ids['val'], prob['val'])}, ev['val'], ids['val'], 0.05)['f1'], th)
               for th in np.linspace(0.1, 0.9, 33))
    thr = float(best[1])
    res = {'feat': a.feat, 'threshold': thr, 'val_f1_50': best[0]}
    for s in [k for k in ('train', 'val', 'test') if k in prob]:
        pred = {c: peaks(p, thr) for c, p in zip(ids[s], prob[s])}
        json.dump(pred, open(out / f'contacts-{s}.json', 'w'))
        for tol in (0.05, 0.1):
            res[f'{s}_{int(tol * 1000)}ms'] = score(pred, ev[s], ids[s], tol)
        res[f'{s}_pred_per_gt'] = sum(map(len, pred.values())) / max(1, sum(len(ev[s][c]['events']) for c in ids[s]))
    torch.save({'state_dict': net.state_dict(), 'feat': a.feat, 'threshold': thr, 'ensemble': a.ensemble}, out / 'detector.pt')
    json.dump(res, open(out / 'metrics.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
