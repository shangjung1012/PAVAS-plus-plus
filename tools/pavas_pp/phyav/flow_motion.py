# Peak image-motion speed per clip from 30 fps optical flow (Farneback, 192 px wide): per frame the 99th
# percentile flow magnitude (px/frame, scaled to image width), peak over the real clip duration.
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
VID = Path(sys.argv[1]); META = sys.argv[2]; OUT = sys.argv[3]
rows = [l.rstrip('\n').split('\t') for l in open(META)][1:]
def one(r):
    vid, dur = r[0], float(r[4])
    cap = cv2.VideoCapture(str(VID / f'{vid}.mp4')); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    prev, mags = None, []
    for _ in range(int(dur * fps)):
        ok, f = cap.read()
        if not ok: break
        g = cv2.cvtColor(cv2.resize(f, (192, 108)), cv2.COLOR_BGR2GRAY)
        if prev is not None:
            fl = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mags.append(float(np.percentile(np.linalg.norm(fl, axis=2), 99)) / 192)
        prev = g
    m = np.array(mags) if mags else np.zeros(1)
    return vid, {'peak': float(m.max()), 'p95': float(np.percentile(m, 95))}
cv2.setNumThreads(1)
with ProcessPoolExecutor(16) as ex:
    res = dict(ex.map(one, rows, chunksize=4))
Path(OUT).write_text(json.dumps(res))
print('done', len(res))
