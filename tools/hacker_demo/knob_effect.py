"""How much does each physics knob change PAVAS's audio?  (paper-presentation hacker demo, part C)

For every clip and every knob setting (object_cond.inference_scale.{mass,velocity}) compare against the
unscaled PAVAS output generated with the same seed:
  d_peak   peak level change (max 50 ms RMS, dB)
  d_rms    whole-clip RMS change (dB)
  d_cent   spectral-centroid change (semitones, frames within 30 dB of the peak)
  mel_l1   mean |log-mel difference| (dB): any change at all, whatever its direction
As a scale for "how big is a real physical change": on PhyAV pairs (same object, gentle vs forceful /
light vs heavy), the GT strong-minus-weak peak difference, and the same difference in MMAudio / PAVAS.

  python knob_effect.py --out /tmp/shangjung/hacker/out --ds pa --gt /tmp/shangjung/phyav/gt_audio \
      --picks /tmp/shangjung/phyav/demo_pairs/picks.json --json knob_pa.json
"""
import argparse
import glob
import json
import os

import librosa
import numpy as np

SR = 16000
SETTINGS = [('v025', 'velocity x0.25'), ('v4', 'velocity x4'), ('m025', 'mass x0.25'), ('m4', 'mass x4'),
            ('mv0', 'mass=velocity=0')]


def load(p):
    y, _ = librosa.load(p, sr=SR, mono=True, duration=8.0)
    return y


def feats(y):
    hop, win = 160, 800  # 10 ms hop, 50 ms window
    rms = librosa.feature.rms(y=y, frame_length=win, hop_length=hop)[0] + 1e-8
    db = 20 * np.log10(rms)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop)) + 1e-10
    cen = librosa.feature.spectral_centroid(S=S, sr=SR)[0]
    n = min(len(db), len(cen))
    keep = db[:n] > db.max() - 30
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=hop, n_mels=80), ref=1.0)
    return dict(peak=float(db.max()), rms=float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-8)),
                cent=float(np.exp(np.average(np.log(cen[:n][keep] + 1), weights=rms[:n][keep]))), mel=mel)


def flacs(out, name):
    d = os.path.join(out, name, name, 'test-sampled', '000000000')
    return {os.path.basename(p)[:-5]: p for p in glob.glob(os.path.join(d, '*.flac'))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--ds', required=True, help='pa | gh')
    ap.add_argument('--gt', required=True)
    ap.add_argument('--picks', default=None)
    ap.add_argument('--json', required=True)
    a = ap.parse_args()

    base = flacs(a.out, f'hk_{a.ds}_pavas')
    mm = flacs(a.out, f'hk_{a.ds}_mmaudio')
    ids = sorted(base)
    F = {('base', i): feats(load(base[i])) for i in ids}
    res = {'clips': ids, 'settings': {}}
    print(f'{a.ds}: {len(ids)} clips, PAVAS knob effect vs unscaled PAVAS (same seed)')
    print(f'{"setting":18s} {"d_peak dB":>10s} {"d_rms dB":>9s} {"d_cent st":>9s} {"mel_l1 dB":>9s}')
    for key, label in SETTINGS:
        fl = flacs(a.out, f'hk_{a.ds}_pavas_{key}')
        rows = []
        for i in ids:
            if i not in fl:
                continue
            f = feats(load(fl[i]))
            b = F[('base', i)]
            n = min(f['mel'].shape[1], b['mel'].shape[1])
            rows.append(dict(id=i, d_peak=f['peak'] - b['peak'], d_rms=f['rms'] - b['rms'],
                             d_cent=12 * np.log2(f['cent'] / b['cent']),
                             mel_l1=float(np.abs(f['mel'][:, :n] - b['mel'][:, :n]).mean())))
        if not rows:
            continue
        m = {k: float(np.mean([r[k] for r in rows])) for k in ['d_peak', 'd_rms', 'd_cent', 'mel_l1']}
        s = {k: float(np.std([r[k] for r in rows])) for k in ['d_peak', 'd_rms']}
        res['settings'][key] = dict(label=label, mean=m, std=s, rows=rows)
        print(f'{label:18s} {m["d_peak"]:+10.2f} {m["d_rms"]:+9.2f} {m["d_cent"]:+9.2f} {m["mel_l1"]:9.2f}')
    # reference: MMAudio vs PAVAS (a different model, same inputs) as the size of an "obvious" change
    rows = []
    for i in ids:
        if i in mm:
            f, b = feats(load(mm[i])), F[('base', i)]
            n = min(f['mel'].shape[1], b['mel'].shape[1])
            rows.append(float(np.abs(f['mel'][:, :n] - b['mel'][:, :n]).mean()))
    if rows:
        res['mel_l1_mmaudio_vs_pavas'] = float(np.mean(rows))
        print(f'{"(ref) MMAudio vs PAVAS":24s} mel_l1 {np.mean(rows):.2f} dB')

    if a.picks:
        print('\nPhyAV pairs: strong-minus-weak peak difference (dB)')
        pairs = []
        knob4 = flacs(a.out, f'hk_{a.ds}_pavas_v4')
        for p in json.load(open(a.picks)):
            ia, ib = p['a'], p['b']
            ga, gb = feats(load(os.path.join(a.gt, ia + '.wav'))), feats(load(os.path.join(a.gt, ib + '.wav')))
            sgn = 1 if gb['peak'] >= ga['peak'] else -1  # which side is the strong one (by GT level)
            strong, weak = (ib, ia) if sgn > 0 else (ia, ib)
            r = dict(gid=p['gid'], strong=strong, weak=weak, GT=abs(gb['peak'] - ga['peak']))
            for name, fl in [('MMAudio', mm), ('PAVAS', base)]:
                if strong in fl and weak in fl:
                    r[name] = feats(load(fl[strong]))['peak'] - feats(load(fl[weak]))['peak']
            if strong in knob4 and weak in base:
                r['PAVAS + v x4 on strong side'] = feats(load(knob4[strong]))['peak'] - feats(load(base[weak]))['peak']
            pairs.append(r)
            print(f"{p['gid']:24s} " + '  '.join(f'{k} {v:+6.1f}' for k, v in r.items() if isinstance(v, float)))
        res['pairs'] = pairs
        for k in ['GT', 'MMAudio', 'PAVAS', 'PAVAS + v x4 on strong side']:
            v = [r[k] for r in pairs if k in r]
            if v:
                print(f'  mean {k:28s} {np.mean(v):+6.2f} dB   sign ok {sum(x > 0 for x in v)}/{len(v)}')
    json.dump(res, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
