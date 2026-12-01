"""Print a signature of a PPE shard's failed clips, or 'OTHER' if any failure is not a
Florence2 segmentation gap (a chunk-start frame with no detected box leaves frames without
masks; deterministic, upstream PAVAS behaviour). Usage: ppe_failsig.py <summary.json>"""
import json, sys
SEG = "Segmentation output missing or incomplete"
try:
    v = json.load(open(sys.argv[1]))["videos"]
except Exception:
    print("OTHER"); sys.exit()
bad = {k: r.get("errors", []) for k, r in v.items() if r.get("status") == "failed"}
if not bad or any(e != [SEG] for e in bad.values()):
    print("OTHER")
else:
    print(",".join(sorted(bad)))
