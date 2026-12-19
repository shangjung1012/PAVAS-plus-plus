import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.home() / 'Documents/PAVAS-plus-plus/tools/pavas_pp'))
import gh_onset_metrics as om
F = Path.home() / 'datasets/greatest_hits/feas'
hits = json.load(open(F / 'gh-test-hits.json')); ids = sorted(hits)
for name in ('gh_mmaudio', 'gh_pavas'):
    dets = om.detect_dir(F / 'gen' / name, ids, 0.03, 0.07)
    r = om.score(dets, hits, 0.05); print(name, 'F1@50', round(r['f1'], 3), 'best shift ms', round(om.best_shift(dets, hits, 0.05) * 1000))
