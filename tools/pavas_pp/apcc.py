"""APCC / APCC-Δ (PAVAS paper, Appendix D.2), re-implemented for PAVAS++.

For each impact onset τ_j in an audio clip (SuperFlux onset detector on a log-mel spectrogram):
  y_j        = ODF(τ_j)                          spectral flux onset strength, eq. (5)
  v_in       = max_{ℓ ∈ N−(τ_j)} v_i^ℓ           pre-onset neighbourhood (PRE frames before ℓ_j)
  v_out      = v_i^{ℓ_j}                         ℓ_j = video frame closest to τ_j
  ΔE_{i,j}   = ½ m_i (v_in² − v_out²)            eq. (7)
The physics come from the PPE outputs of the *video* (mass json, instant_speeds.csv), so they are the
same for GT and every model; only the audio (and hence the onsets) changes. The paper leaves the
object choice per onset open; we take the object with the largest |ΔE| at that onset (--assoc max)
or the sum over objects (--assoc sum). Per video, ΔE and y are z-normalised (videos with < MIN_EV
events or zero variance are skipped); then a Pearson correlation per class gives APCC_c, and
  APCC-Δ = mean_c |APCC_GT,c − APCC_model,c|                                   eq. (8)

Sanity checks from the paper (D.3): --shuffle permutes ΔE across classes (APCC-Δ should get worse),
--noise σ multiplies mass and velocity by lognormal noise.

  python tools/pavas_pp/apcc.py --tsv vgg-test.tsv --ppe_root <ppe> --gt_dir <gt wavs> \
      --pred_dir <run>/<tag>-sampled [--pred_dir ...] [--ids ids.txt] [--out apcc.json]
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pavas'))
from core.data.object_conditions import _masked_moving_average  # noqa: E402

IMPACT = ["basketball bounce", "bowling impact", "hammering nails", "bouncing on trampoline",
          "opening or closing car doors", "striking pool", "striking bowling", "forging swords",
          "chopping wood", "door slamming"]
SR, HOP, NFFT, NMELS = 16000, 160, 1024, 128   # 10 ms hop
FPS = 8                                        # PPE velocity frame rate
DUR = 8.0


SMOOTH = 0   # >1: speed = |moving average of the 3D velocity| over K present frames (PAVAS++ loader)


def load_physics(ppe_root, vid):
    """-> mass (O,), speed (O, T) with NaN where absent. Raw PPE speed (as in PAVAS) unless SMOOTH > 1."""
    mj = Path(ppe_root) / 'mass' / vid / 'mass_estimation.json'
    vroot = Path(ppe_root) / 'velocity' / vid
    if not mj.exists() or not vroot.exists():
        return None
    est = json.load(open(mj)).get('mass_estimation', {})
    masses, speeds = [], []
    for pdir in sorted([d for d in vroot.iterdir() if d.is_dir() and d.name.isdigit()], key=lambda d: int(d.name)):
        f = pdir / 'speeds' / 'instant_speeds.csv'
        if not f.exists():
            continue
        rows = defaultdict(dict)
        names = {}
        for r in csv.DictReader(open(f)):
            try:
                lid, tf = int(r['label_id']), int(r['to_frame'])
                names[lid] = r['text_prompt']
                ok = r.get('present_from') == '1' and r.get('present_to') == '1' and r['speed_mps'] not in ('', 'None')
                if ok and np.isfinite(float(r['speed_mps'])):
                    if SMOOTH > 1:
                        dt = float(r['dt_s'])
                        c0 = np.array([float(r[k]) for k in ('cx_from', 'cy_from', 'cz_from')])
                        c1 = np.array([float(r[k]) for k in ('cx_to', 'cy_to', 'cz_to')])
                        rows[lid][tf] = (c1 - c0) / dt
                    else:
                        rows[lid][tf] = float(r['speed_mps'])
            except (KeyError, ValueError):
                continue
        for lid, fr in rows.items():
            m = est.get(names[lid], {})
            m = m.get('weight_kg') if isinstance(m, dict) else m
            try:
                m = float(m)
            except (TypeError, ValueError):
                continue
            T = int(FPS * DUR)
            if SMOOTH > 1:
                vv, pm = np.zeros((1, T, 3), np.float32), np.zeros((1, T), bool)
                for tf, v in fr.items():
                    if 0 <= tf < T and np.all(np.isfinite(v)):
                        vv[0, tf], pm[0, tf] = v, True
                sm = _masked_moving_average(vv, pm, SMOOTH)[0]
                s = np.where(pm[0], np.linalg.norm(sm, axis=-1), np.nan)
            else:
                s = np.full(T, np.nan)
                for tf, v in fr.items():
                    if 0 <= tf < s.size:
                        s[tf] = v
            masses.append(min(max(m, 0.0), 10000.0)); speeds.append(s)
    if not masses:
        return None
    return np.array(masses), np.stack(speeds)


ONSET = dict(wait_s=0.25, delta=0.07, rel=0.0, top_k=0)


def onsets(path):
    y, _ = librosa.load(path, sr=SR, mono=True, duration=DUR)
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=NFFT, hop_length=HOP, n_mels=NMELS,
                                                           fmin=27.5, fmax=SR / 2))
    # SuperFlux: spectral flux against a frequency max-filtered reference `lag` frames back
    odf = librosa.onset.onset_strength(S=S, sr=SR, hop_length=HOP, lag=2, max_size=3)
    on = librosa.onset.onset_detect(onset_envelope=odf, sr=SR, hop_length=HOP, units='frames', backtrack=False,
                                    wait=max(1, int(ONSET['wait_s'] * SR / HOP)), delta=ONSET['delta'])
    if len(on) and ONSET['rel'] > 0:      # keep impact-like onsets: strength >= rel * strongest in the clip
        on = on[odf[on] >= ONSET['rel'] * odf[on].max()]
    if ONSET['top_k'] > 0 and len(on) > ONSET['top_k']:
        on = np.sort(on[np.argsort(odf[on])[::-1][:ONSET['top_k']]])
    return librosa.frames_to_time(on, sr=SR, hop_length=HOP), odf[on]


def events(audio, phys, pre, assoc, rng=None, noise=0.0):
    mass, speed = phys
    if noise > 0 and rng is not None:
        mass = mass * np.exp(rng.normal(0, noise, mass.shape))
        speed = speed * np.exp(rng.normal(0, noise, speed.shape))
    t, y = onsets(audio)
    dE, ys = [], []
    for tj, yj in zip(t, y):
        l = int(round(tj * FPS))
        if l < 1 or l >= speed.shape[1]:
            continue
        win = speed[:, max(0, l - pre):l]
        vin = np.nanmax(np.where(np.isnan(win), -np.inf, win), axis=1)
        vout = speed[:, l]
        ok = np.isfinite(vin) & np.isfinite(vout)
        if not ok.any():
            continue
        e = 0.5 * mass[ok] * (vin[ok] ** 2 - vout[ok] ** 2)
        dE.append(e[np.argmax(np.abs(e))] if assoc == 'max' else e.sum())
        ys.append(yj)
    return np.array(dE), np.array(ys)


def znorm(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-12 else None


def apcc(clips, audio_of, ppe_root, pre, assoc, min_ev, shuffle=False, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n_vid = n_ev = 0
    pool = []
    for vid, label in clips:
        phys = load_physics(ppe_root, vid)
        a = audio_of(vid)
        if phys is None or a is None:
            continue
        dE, y = events(a, phys, pre, assoc, rng, noise)
        if len(y) < min_ev:
            continue
        zE, zy = znorm(dE), znorm(y)
        if zE is None or zy is None:
            continue
        pool.append((label, zE, zy))
        n_vid += 1; n_ev += len(y)
    if shuffle:  # inter-class shuffling of the physical magnitude changes
        allE = np.concatenate([p[1] for p in pool]); rng.shuffle(allE)
        k = 0
        for i, (lab, zE, zy) in enumerate(pool):
            pool[i] = (lab, allE[k:k + len(zE)], zy); k += len(zE)
    LAST['pool'] = pool
    return class_corr(pool), n_vid, n_ev


LAST = {}


def class_corr(pool):
    per_class = defaultdict(lambda: ([], []))
    for lab, zE, zy in pool:
        per_class[lab][0].extend(zE); per_class[lab][1].extend(zy)
    return {c: float(np.corrcoef(e, y)[0, 1]) for c, (e, y) in per_class.items() if len(e) >= 3}


def boot_delta(pool_gt, pool_m, n=300, seed=0):
    """Bootstrap over videos (within the GT and the model pools): mean and std of APCC-Δ."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        g = class_corr([pool_gt[i] for i in rng.integers(0, len(pool_gt), len(pool_gt))])
        m = class_corr([pool_m[i] for i in rng.integers(0, len(pool_m), len(pool_m))])
        cs = [c for c in g if c in m]
        out.append(np.mean([abs(g[c] - m[c]) for c in cs]))
    return float(np.mean(out)), float(np.std(out))


def finder(d):
    d = Path(d)
    def f(vid):
        for ext in ('.flac', '.wav'):
            p = d / f'{vid}{ext}'
            if p.exists():
                return str(p)
        return None
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tsv', required=True, help='test TSV (id, label)')
    ap.add_argument('--ppe_root', required=True)
    ap.add_argument('--gt_dir', required=True)
    ap.add_argument('--pred_dir', action='append', default=[], help='generated audio dir (repeatable)')
    ap.add_argument('--ids', default=None, help='optional id list (VGG-Impact subset)')
    ap.add_argument('--pre', type=int, default=3, help='pre-onset neighbourhood in video frames')
    ap.add_argument('--assoc', choices=['max', 'sum'], default='max')
    ap.add_argument('--min_events', type=int, default=2)
    ap.add_argument('--noise', type=float, nargs='*', default=[])
    ap.add_argument('--wait_s', type=float, default=0.25, help='min onset separation (s)')
    ap.add_argument('--delta', type=float, default=0.07, help='librosa peak-pick threshold')
    ap.add_argument('--rel', type=float, default=0.0, help='keep onsets >= rel * max strength in clip')
    ap.add_argument('--top_k', type=int, default=3, help='keep the k strongest onsets per clip (0 = all); 3 gave the strongest shuffle sensitivity on GT test audio')
    ap.add_argument('--smooth', type=int, default=0, help='smoothed 3D speed over K frames (0 = raw PPE speed)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    ONSET.update(wait_s=a.wait_s, delta=a.delta, rel=a.rel, top_k=a.top_k)
    global SMOOTH
    SMOOTH = a.smooth
    keep = set(open(a.ids).read().split()) if a.ids else None
    clips = [(r['id'], r['label']) for r in csv.DictReader(open(a.tsv), delimiter='\t')
             if r['label'] in IMPACT and (keep is None or r['id'] in keep)]
    kw = dict(ppe_root=a.ppe_root, pre=a.pre, assoc=a.assoc, min_ev=a.min_events)
    gt, nv, ne = apcc(clips, finder(a.gt_dir), **kw)
    pool_gt = LAST['pool']
    out = {'settings': vars(a), 'clips': len(clips), 'gt': {'videos': nv, 'events': ne, 'apcc': gt}, 'models': {}}
    print(f'GT: {nv} videos, {ne} events; APCC_GT mean {np.mean(list(gt.values())):.3f}')

    def delta(m):
        cs = [c for c in gt if c in m]
        return float(np.mean([abs(gt[c] - m[c]) for c in cs])) if cs else float('nan')
    sh, _, _ = apcc(clips, finder(a.gt_dir), shuffle=True, **kw)
    out['gt_shuffled_delta'] = delta(sh)
    out['gt_vs_gt_boot'] = boot_delta(pool_gt, pool_gt, seed=1)   # resampling noise floor
    print(f'  noise floor: GT vs bootstrap-resampled GT  APCC-Δ = {out["gt_vs_gt_boot"][0]:.3f} ± {out["gt_vs_gt_boot"][1]:.3f}')
    print(f'  sanity: GT audio vs class-shuffled ΔE  APCC-Δ = {delta(sh):.3f} (0 = no sensitivity)')
    for s in a.noise:
        nz, _, _ = apcc(clips, finder(a.gt_dir), noise=s, **kw)
        out.setdefault('gt_noise_delta', {})[str(s)] = delta(nz)
        print(f'  sanity: GT audio, lognormal noise σ={s} on m,v  APCC-Δ = {delta(nz):.3f}')
    for d in a.pred_dir:
        m, nv, ne = apcc(clips, finder(d), **kw)
        bm, bs = boot_delta(pool_gt, LAST['pool'])
        out['models'][d] = {'videos': nv, 'events': ne, 'apcc': m, 'apcc_delta': delta(m),
                            'apcc_delta_boot_mean': bm, 'apcc_delta_boot_std': bs}
        print(f'{d}: {nv} videos, {ne} events; APCC-Δ = {delta(m):.3f}  (bootstrap {bm:.3f} ± {bs:.3f})')
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    sys.exit(main())
