"""Can hit (contact) times be predicted from the cached MMAudio visual features of GH test clips?
Synchformer features (192 x 768 per 8 s clip, 24 fps) -> small temporal conv net -> per-frame hit prob ->
peak picking -> onset F1 vs annotated hits. 5-fold CV over clips (one clip per video, so folds split videos).
"""
import argparse, json
import numpy as np
import torch, torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument('--cache', required=True)
ap.add_argument('--hits', required=True)
ap.add_argument('--feat', default='sync', choices=['sync', 'clip'])
ap.add_argument('--out', required=True)
a = ap.parse_args()
meta = json.load(open(f'{a.cache}/meta.json'))
key = f'{a.feat}_features'
shape = meta[key]['shape']
X = np.memmap(f'{a.cache}/{key}.memmap', dtype=np.float32, mode='r', shape=tuple(shape)).copy()
ids = [l.split('\t')[0] for l in open(f'{a.cache}/vgg-gh-test.tsv').read().strip().split('\n')[1:]]
hits = json.load(open(a.hits))
N, T, D = X.shape
fps = T / 8.0
tt = (np.arange(T) + 0.5) / fps
Y = np.zeros((N, T), np.float32)
for i, c in enumerate(ids):
    for h in hits.get(c, []):
        j = int(h * fps)
        for d, v in ((-1, 0.5), (1, 0.5), (0, 1.0)):
            if 0 <= j + d < T:
                Y[i, j + d] = max(Y[i, j + d], v)


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.LayerNorm(D))
        s.c = nn.Sequential(nn.Conv1d(D, 256, 5, padding=2), nn.GELU(), nn.Dropout(0.2),
                            nn.Conv1d(256, 256, 5, padding=2), nn.GELU(), nn.Conv1d(256, 1, 1))

    def forward(s, x):
        return s.c(s.f(x).transpose(1, 2)).squeeze(1)


def peaks(p, thr, mind):
    out = []
    for j in range(1, len(p) - 1):
        if p[j] >= thr and p[j] >= p[j - 1] and p[j] >= p[j + 1]:
            if not out or tt[j] - out[-1] >= mind:
                out.append(tt[j])
    return out


def f1(pred, gt, tol):
    gt = list(gt); used = set(); tp = 0
    for p in pred:
        best = None
        for k, g in enumerate(gt):
            if k not in used and abs(p - g) <= tol and (best is None or abs(p - g) < abs(p - gt[best])):
                best = k
        if best is not None:
            used.add(best); tp += 1
    P = tp / max(1, len(pred)); R = tp / max(1, len(gt))
    return 2 * P * R / max(1e-9, P + R)


rng = np.random.RandomState(0)
perm = rng.permutation(N)
folds = np.array_split(perm, 5)
ths = [0.5] * 5
probs = np.zeros((N, T), np.float32)
dev = 'cuda'
for k in range(5):
    te = folds[k]; tr = np.concatenate([folds[j] for j in range(5) if j != k])
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
    xt = torch.tensor(X[tr]).to(dev); yt = torch.tensor(Y[tr]).to(dev)
    pw = torch.tensor((1 - Y[tr]).sum() / Y[tr].sum()).to(dev)
    for ep in range(300):
        idx = torch.randint(0, len(tr), (32,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(xt[idx]), yt[idx], pos_weight=pw)
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        probs[te] = torch.sigmoid(net(torch.tensor(X[te]).to(dev))).cpu().numpy()
        # choose threshold on train fold
        ptr = torch.sigmoid(net(xt)).cpu().numpy()
    best = max(((np.mean([f1(peaks(ptr[i], th, 0.15), hits[ids[tr[i]]], 0.05) for i in range(len(tr))]), th)
                for th in np.linspace(0.2, 0.95, 16)))
    ths[k] = best[1]
res = {'feat': a.feat, 'fps': fps}
for tol in (0.05, 0.1):
    sc = []
    for te, th in zip(folds, ths):
        sc += [f1(peaks(probs[i], th, 0.15), hits[ids[i]], tol) for i in te]
    res[f'F1@{int(tol*1000)}ms'] = float(np.mean(sc))
# chance: random peaks at GT rate
sc = []
for i, c in enumerate(ids):
    n = len(hits[c]); rp = sorted(rng.uniform(0, 8, n))
    sc.append(f1(rp, hits[c], 0.05))
res['chance_F1@50ms'] = float(np.mean(sc))
print(res)
json.dump(res, open(a.out, 'w'), indent=1)
