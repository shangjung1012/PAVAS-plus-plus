"""Validate PPE outputs as the PAVAS training data loader will use them.
For every clip of a split that passes skip_no_prompt (mass json + >=1 velocity CSV), every file the
loader reads must parse: mass_estimation.json, each prompt's instant_speeds.csv (full timeline over
the prompt's frames), FL2_text_prompt/prompt.json and every FL2_mask_data/mask_*.npz.
Usage: validate_ppe.py <ppe_root> <split tsv>... [--workers N] [--bad-out FILE]"""
import argparse, csv, json, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, "/project/shangjung/PAVAS/precompute/ppe/scripts")
import run_ppe_pipeline as P


def check(args):
    root, vid = args
    root = Path(root)
    mass = root / "mass" / vid / "mass_estimation.json"
    vdir = root / "velocity" / vid
    prompts = sorted(int(d.name) for d in vdir.iterdir() if d.is_dir() and d.name.isdigit()
                     and (d / "speeds" / "instant_speeds.csv").exists()) if vdir.is_dir() else []
    if not mass.exists() or not prompts:
        nomove = (vdir / "no_moving_objects.json").exists()
        return vid, "no_moving" if nomove else "dropped", []
    bad = []
    try:
        m = json.loads(mass.read_text())
        if not isinstance(m.get("mass_estimation"), dict):
            bad.append(f"{mass}: no mass_estimation")
    except Exception as e:
        bad.append(f"{mass}: {e}")
    for p in prompts:
        sdir = root / "segmentation" / vid / str(p)
        try:
            json.loads((sdir / "FL2_text_prompt" / "prompt.json").read_text())["prompt"]
        except Exception as e:
            bad.append(f"{sdir}/prompt.json: {e}")
        masks = sorted((sdir / "FL2_mask_data").glob("mask_*.npz"))
        if not masks:
            bad.append(f"{sdir}: no masks")
        for f in masks:
            try:
                with np.load(f) as z:
                    for k in z.files:
                        z[k]
            except Exception as e:
                bad.append(f"{f}: {e}")
        csvp = vdir / str(p) / "speeds" / "instant_speeds.csv"
        if masks and not P.velocity_ready(csvp, vid, p, len(masks)):
            bad.append(f"{csvp}: invalid or incomplete timeline")
    return vid, "bad" if bad else "ok", bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ppe_root"); ap.add_argument("tsvs", nargs="+")
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--bad-out")
    a = ap.parse_args()
    allbad = []
    for tsv in a.tsvs:
        ids = [l.split("\t")[0] for l in Path(tsv).read_text().splitlines()[1:] if l.strip()]
        counts = {}
        with ProcessPoolExecutor(a.workers) as ex:
            for vid, st, bad in ex.map(check, [(a.ppe_root, i) for i in ids], chunksize=16):
                counts[st] = counts.get(st, 0) + 1
                allbad += [(vid, b) for b in bad]
        print(f"[{Path(tsv).name}] clips={len(ids)} " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())), flush=True)
    for vid, b in allbad[:30]:
        print("  BAD", b)
    if a.bad_out:
        Path(a.bad_out).write_text("".join(sorted({v + "\n" for v, _ in allbad})))
    print(f"bad clips: {len({v for v, _ in allbad})}, bad files: {len(allbad)}")
    sys.exit(1 if allbad else 0)


if __name__ == "__main__":
    main()
