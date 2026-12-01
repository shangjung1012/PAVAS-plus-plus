"""Filter PAVAS sets/vgg-{train,val,test}.tsv to the impact / non-impact subset.

Impact classes = the 10 VGG-Impact classes from the PAVAS paper (arXiv 2512.08282, Appendix D.1).
Non-impact classes are capped per class in the train split so the two groups stay balanced.

Usage: python make_subset.py <PAVAS sets dir> <output dir>
"""
import random
import sys
from collections import defaultdict
from pathlib import Path

IMPACT = [  # VGG-Impact (PAVAS paper, Appendix D.1)
    "basketball bounce", "bowling impact", "hammering nails", "bouncing on trampoline",
    "opening or closing car doors", "striking pool", "striking bowling", "forging swords",
    "chopping wood", "door slamming",
]
NON_IMPACT = [
    "playing violin, fiddle", "playing cello", "playing flute", "helicopter",
    "lawn mowing", "vacuum cleaner cleaning floors", "stream burbling",
    "ocean burbling", "cat purring", "motorboat, speedboat acceleration",
]
NON_IMPACT_TRAIN_CAP = 500  # per class, train split only
SEED = 0

sets_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
keep = set(IMPACT) | set(NON_IMPACT)
assert len(keep) == 20

for split in ["train", "val", "test"]:
    lines = (sets_dir / f"vgg-{split}.tsv").read_text().splitlines()
    header, rows = lines[0], [l for l in lines[1:] if l]
    by_cls = defaultdict(list)
    for l in rows:
        label = l.split("\t", 1)[1]
        if label in keep:
            by_cls[label].append(l)
    missing = keep - set(by_cls)
    if missing:
        print(f"  WARNING: classes absent in {split}: {sorted(missing)}")

    sel = []
    for label in IMPACT + NON_IMPACT:
        items = by_cls.get(label, [])
        if split == "train" and label in NON_IMPACT and len(items) > NON_IMPACT_TRAIN_CAP:
            items = sorted(random.Random(f"{SEED}-{label}").sample(items, NON_IMPACT_TRAIN_CAP))
        sel.extend(items)
    (out_dir / f"vgg-{split}.tsv").write_text("\n".join([header] + sel) + "\n")
    n_imp = sum(l.split("\t", 1)[1] in IMPACT for l in sel)
    print(f"{split:5s} total={len(sel):6d} impact={n_imp:5d} non_impact={len(sel) - n_imp:5d}")

(out_dir / "classes.txt").write_text(
    "# impact (VGG-Impact, PAVAS paper Appendix D.1)\n" + "\n".join(IMPACT)
    + "\n# non_impact\n" + "\n".join(NON_IMPACT) + "\n")
