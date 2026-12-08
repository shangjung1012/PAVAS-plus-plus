"""Greatest Hits material-probe feasibility check.

1. Real 8 s windows from GH train/test videos (label = majority annotated material, >=3 labelled hits, share>=0.6).
2. PaSST (hear21passt) 768-d embedding of the loudness-normalised clip -> logistic regression (train split only).
3. Report accuracy on real test windows, on the 244 gh-test GT clips, and on generated gh-test outputs.
4. DSP oracle: EQ-transfer every gh-test GT clip to each other material (ratio of the train-set mean
   power spectra), re-classify -> flip rate (fraction classified as the target material).

python material_probe.py --root /project/data/greatest_hits/vis-data-256 --pp /project/data/greatest_hits/pavaspp \
   --pred gh_mmaudio=/path/to/flacs ... --out probe.json
"""
import argparse, contextlib, io, json, pickle, random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import soundfile as sf
from math import gcd
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score

SR = 32000
DUR = 8.0
N = int(SR * DUR)


def read_hits(p):
    out = []
    for line in open(p):
        f = line.split()
        if len(f) >= 2:
            try:
                out.append((float(f[0]), f[1]))
            except ValueError:
                pass
    return out


def load(path, sr=SR):
    w, s = sf.read(str(path), dtype='float32', always_2d=True)
    w = w.mean(1)
    if s != sr:
        g = gcd(s, sr)
        w = resample_poly(w, sr // g, s // g).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(w))


def fit_len(w):
    return w[:N] if w.numel() >= N else torch.nn.functional.pad(w, (0, N - w.numel()))


def lnorm(w, target_db=-25.0):
    rms = w.pow(2).mean().sqrt().clamp_min(1e-6)
    return w * (10 ** (target_db / 20) / rms)


def windows(root, vids, step, cap, rng):
    out = []
    for v in vids:
        hf = root / f'{v}_times.txt'
        wf = root / f'{v}_denoised.wav'
        if not hf.exists() or not wf.exists():
            continue
        hits = read_hits(hf)
        info = sf.info(str(wf))
        dur = info.frames / info.samplerate
        cand = []
        s = 0.0
        while s + DUR <= dur:
            mats = Counter(m for t, m in hits if s <= t <= s + DUR and m != 'None')
            if mats:
                m, c = mats.most_common(1)[0]
                if c >= 3 and c / sum(mats.values()) >= 0.6:
                    cand.append((s, m))
            s += step
        rng.shuffle(cand)
        for s, m in cand[:cap]:
            out.append((v, s, m))
    return out


class Embedder:
    def __init__(self, dev):
        import contextlib, io, warnings
        warnings.filterwarnings('ignore')
        from hear21passt.base import get_basic_model
        with contextlib.redirect_stdout(io.StringIO()):   # PaSST prints its whole architecture
            self.m = get_basic_model(mode='all').to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def __call__(self, wavs, bs=32):
        feats = []
        for i in range(0, len(wavs), bs):
            x = torch.stack([fit_len(w) for w in wavs[i:i + bs]]).to(self.dev)
            x = torch.nn.functional.pad(x, (0, 320000 - N))  # PaSST expects 10 s
            with contextlib.redirect_stdout(io.StringIO()):   # and its tensor shapes on the first batch
                feats.append(self.m(x)[:, 527:].float().cpu())
        return torch.cat(feats).numpy()


class ClapEmbedder:
    """Second, independent judge: LAION-CLAP (HTS-AT audio encoder, 48 kHz) audio embeddings (512-d)."""

    def __init__(self, dev, name='laion/clap-htsat-unfused'):
        import warnings
        warnings.filterwarnings('ignore')
        from transformers import ClapModel, ClapProcessor
        self.m = ClapModel.from_pretrained(name).to(dev).eval()
        self.p = ClapProcessor.from_pretrained(name)
        self.dev = dev

    @torch.no_grad()
    def __call__(self, wavs, bs=32):
        feats = []
        for i in range(0, len(wavs), bs):
            x = [resample_poly(fit_len(w).numpy(), 3, 2).astype(np.float32) for w in wavs[i:i + bs]]  # 32k -> 48k
            inp = self.p(audio=x, sampling_rate=48000, return_tensors='pt').to(self.dev)
            out = self.m.get_audio_features(**inp)
            if not torch.is_tensor(out):   # newer transformers return a model output
                out = out.pooler_output
            feats.append(out.float().cpu())
        return torch.cat(feats).numpy()


def make_embedder(kind, dev):
    return ClapEmbedder(dev) if kind == 'clap' else Embedder(dev)


def mean_spec(wavs, nfft=2048):
    win = torch.hann_window(nfft)
    acc = 0
    for w in wavs:
        S = torch.stft(fit_len(w), nfft, nfft // 4, window=win, return_complex=True).abs().pow(2).mean(-1)
        acc = acc + S
    return acc / len(wavs)


def eq_transfer(w, H, nfft=2048):
    win = torch.hann_window(nfft)
    X = torch.stft(fit_len(w), nfft, nfft // 4, window=win, return_complex=True)
    y = torch.istft(X * H[:, None], nfft, nfft // 4, window=win, length=N)
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--pp', required=True)
    ap.add_argument('--gt_dir', default=None)
    ap.add_argument('--pred', nargs='*', default=[])
    ap.add_argument('--out', required=True)
    ap.add_argument('--min_class', type=int, default=30)
    ap.add_argument('--embed', default='passt', choices=['passt', 'clap'])
    ap.add_argument('--clf', default=None, help='pickle path: save classifier, or load it and only score --pred/--swap')
    ap.add_argument('--swap', nargs='*', default=[], help='target=dir: generated with caption naming target material')
    a = ap.parse_args()
    rng = random.Random(0)
    root, pp = Path(a.root), Path(a.pp)
    dev = 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = True
    emb = make_embedder(a.embed, dev)
    if a.clf and Path(a.clf).exists():
        return score_only(a, emb)

    tr_v = [l.strip() for l in open(root / 'train.txt') if l.strip()]
    te_v = [l.strip() for l in open(root / 'test.txt') if l.strip()]
    tr = windows(root, tr_v, 4.0, 8, rng)
    te = windows(root, te_v, 8.0, 4, rng)
    cnt = Counter(m for *_, m in tr)
    classes = sorted(m for m, c in cnt.items() if c >= a.min_class)
    print('train windows', len(tr), 'test windows', len(te), 'classes', len(classes), dict(cnt))
    tr = [x for x in tr if x[2] in classes]
    te = [x for x in te if x[2] in classes]

    cache = {}

    def wav_of(v, s):
        key = v
        if key not in cache:
            cache.clear()
            cache[key] = load(root / f'{v}_denoised.wav')
        w = cache[key]
        return w[int(s * SR): int(s * SR) + N].clone()

    tr_w = [lnorm(wav_of(v, s)) for v, s, _ in sorted(tr)]
    tr_y = [m for _, _, m in sorted(tr)]
    te_w = [lnorm(wav_of(v, s)) for v, s, _ in sorted(te)]
    te_y = [m for _, _, m in sorted(te)]
    Xtr, Xte = emb(tr_w), emb(te_w)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=0.5, max_iter=3000, class_weight='balanced').fit(sc.transform(Xtr), tr_y)
    pred = lambda X: clf.predict(sc.transform(X))
    if a.clf:
        pickle.dump({'sc': sc, 'clf': clf, 'classes': classes}, open(a.clf, 'wb'))
    res = {'classes': classes, 'n_train': len(tr_y), 'n_test_windows': len(te_y)}
    p = pred(Xte)
    res['real_test_windows'] = {'acc': accuracy_score(te_y, p), 'bacc': balanced_accuracy_score(te_y, p)}
    per = defaultdict(list)
    for y, q in zip(te_y, p):
        per[y].append(y == q)
    res['real_test_per_class'] = {k: [float(np.mean(v)), len(v)] for k, v in sorted(per.items())}
    print(res['real_test_windows'], res['real_test_per_class'])

    # gh-test clips
    lab = {}
    for line in list(open(pp / 'gh-test.tsv'))[1:]:
        cid, l = line.rstrip('\n').split('\t')
        m = l.replace('hitting ', '').replace(' with a stick', '')
        if m in classes:
            lab[cid] = m
    ids = sorted(lab)
    gtd = Path(a.gt_dir) if a.gt_dir else pp / 'gt_audio'
    gt_w = [lnorm(load(gtd / f'{c}.wav')) for c in ids]
    Xgt = emb(gt_w)
    pg = pred(Xgt)
    y = [lab[c] for c in ids]
    res['gh_test_gt'] = {'n': len(ids), 'acc': accuracy_score(y, pg), 'bacc': balanced_accuracy_score(y, pg)}
    print('gh-test GT', res['gh_test_gt'])
    for spec in a.pred:
        name, d = spec.split('=', 1)
        d = Path(d)
        ok = [c for c in ids if (d / f'{c}.flac').exists()]
        Xp = emb([lnorm(load(d / f'{c}.flac')) for c in ok])
        pp_ = pred(Xp)
        yy = [lab[c] for c in ok]
        res[name] = {'n': len(ok), 'acc': accuracy_score(yy, pp_), 'bacc': balanced_accuracy_score(yy, pp_)}
        print(name, res[name])

    # DSP oracle: EQ transfer GT clip (material A) -> target B
    by = defaultdict(list)
    for w, m in zip(tr_w, tr_y):
        by[m].append(w)
    S = {m: mean_spec(rng.sample(v, min(len(v), 150))) for m, v in by.items()}
    flips = defaultdict(list)
    batch_w, batch_meta = [], []

    def flush():
        if not batch_w:
            return
        q = pred(emb([lnorm(x) for x in batch_w]))
        for (src, tgt), r in zip(batch_meta, q):
            flips[(src, tgt)].append(r == tgt)
        batch_w.clear(); batch_meta.clear()

    for c, w in zip(ids, gt_w):
        src = lab[c]
        for tgt in classes:
            if tgt == src:
                continue
            H = (S[tgt] / S[src].clamp_min(1e-10)).sqrt().clamp(0.01, 100)
            batch_w.append(eq_transfer(w, H)); batch_meta.append((src, tgt))
            if len(batch_w) >= 256:
                flush()
    flush()
    tgt_rate = defaultdict(list)
    for (s_, t_), v in flips.items():
        tgt_rate[t_] += v
    res['eq_flip_overall'] = float(np.mean([x for v in flips.values() for x in v]))
    res['eq_flip_by_target'] = {k: [float(np.mean(v)), len(v)] for k, v in sorted(tgt_rate.items())}
    res['chance'] = 1 / len(classes)
    print('EQ flip overall', res['eq_flip_overall'], res['eq_flip_by_target'])
    json.dump(res, open(a.out, 'w'), indent=1)


def gh_labels(pp, classes):
    lab = {}
    for line in list(open(pp / 'gh-test.tsv'))[1:]:
        cid, l = line.rstrip('\n').split('\t')
        m = l.replace('hitting ', '').replace(' with a stick', '')
        lab[cid] = m
    return lab


def score_only(a, emb):
    d = pickle.load(open(a.clf, 'rb'))
    sc, clf, classes = d['sc'], d['clf'], d['classes']
    pred = lambda X: clf.predict(sc.transform(X))
    lab = gh_labels(Path(a.pp), classes)
    res = json.load(open(a.out)) if Path(a.out).exists() else {}
    for spec in a.pred:
        name, dd = spec.split('=', 1)
        ok = sorted(c for c in lab if lab[c] in classes and (Path(dd) / f'{c}.flac').exists())
        q = pred(emb([lnorm(load(Path(dd) / f'{c}.flac')) for c in ok]))
        yy = [lab[c] for c in ok]
        res[name] = {'n': len(ok), 'acc': accuracy_score(yy, q), 'bacc': balanced_accuracy_score(yy, q)}
        print(name, res[name])
    sw = res.setdefault('text_swap', {})
    for spec in a.swap:
        tgt, dd = spec.split('=', 1)
        fp = lambda c: next((Path(dd) / f'{c}{e}' for e in ('.flac', '.wav') if (Path(dd) / f'{c}{e}').exists()), None)
        ok = sorted(c for c in lab if fp(c) is not None and lab[c] != tgt)
        q = pred(emb([lnorm(load(fp(c))) for c in ok]))
        src_ok = [c for c, r in zip(ok, q) if lab[c] in classes]
        sw[tgt] = {'n': len(ok), 'flip_to_target': float(np.mean([r == tgt for r in q])),
                   'still_source': float(np.mean([r == lab[c] for c, r in zip(ok, q) if lab[c] in classes])) if src_ok else None,
                   'pred_hist': dict(Counter(q).most_common(5))}
        print('swap', tgt, sw[tgt])
    if sw:
        res['text_swap_flip_mean'] = float(np.mean([v['flip_to_target'] for v in sw.values()]))
    json.dump(res, open(a.out, 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
