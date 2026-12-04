"""Impact-centroid direction vs GT on the groups where the GT shift is significant (95% CI excludes 0):
sign agreement, slope and r of model vs GT deltas (semitones).  python timbre_summary.py gt.json name=run.json ..."""
import json, sys
import numpy as np
gt = json.load(open(sys.argv[1]))
sig = [g for g, v in gt.items() if v['cen_ci'][0] > 0 or v['cen_ci'][1] < 0]
print(f'{len(sig)} GT-significant groups:', ' '.join(f"{g[-4:]}({gt[g]['factor'][0]}){gt[g]['cen']:+.1f}" for g in sig))
for arg in sys.argv[2:]:
    n, p = arg.split('=', 1); r = json.load(open(p))
    x = np.array([gt[g]['cen'] for g in sig]); y = np.array([r[g]['cen'] for g in sig])
    ag = int((np.sign(x) == np.sign(y)).sum())
    print(f'{n:14s} sign {ag}/{len(sig)}  slope {np.polyfit(x, y, 1)[0]:+.2f}  r {np.corrcoef(x, y)[0, 1]:+.2f}  '
          + ' '.join(f'{v:+.1f}' for v in y))
