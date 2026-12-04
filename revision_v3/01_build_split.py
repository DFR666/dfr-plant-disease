# -*- coding: utf-8 -*-
"""
Build a source-grouped train/val/test split for the augmented PlantVillage set.

Audit result: 63.07% of the original valid images share a source UUID with
train, i.e. the shipped split leaks augmented copies. Filenames follow

    <source-uuid>___<original name>[_<augmentation>].JPG

so grouping by the UUID prefix recovers the true source image exactly.

This script re-splits by source group (all augmentations of one leaf stay in
one split), stratified per class 70/10/20.

Output:
    revision_v3/split_v3.json
    revision_v3/split_v3_summary.txt
"""
import os
import io
import sys
import json
import random
import collections

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = os.environ.get(
    "PLANT_DATA_ROOT",
    r"E:\archive\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SEED = 42
RATIOS = (0.70, 0.10, 0.20)  # train / val / test


def main():
    classes = sorted(
        d for d in os.listdir(os.path.join(ROOT, "train"))
        if os.path.isdir(os.path.join(ROOT, "train", d))
    )
    print("classes:", len(classes))

    # group every file by (class, source uuid); original dir name is kept in the path
    groups = collections.defaultdict(list)
    for split in ("train", "valid"):
        for cls in classes:
            d = os.path.join(ROOT, split, cls)
            if not os.path.isdir(d):
                continue
            for f in os.listdir(d):
                src = f.split("___")[0].lower()
                groups[(cls, src)].append(f"{split}/{cls}/{f}")

    print("total files:", sum(len(v) for v in groups.values()),
          "unique sources:", len(groups))

    rng = random.Random(SEED)
    out = {"train": [], "val": [], "test": []}
    per_class = {}

    for cls in classes:
        keys = sorted(k for (c, k) in groups if c == cls)
        rng.shuffle(keys)
        n = len(keys)
        n_test = max(1, round(n * RATIOS[2]))
        n_val = max(1, round(n * RATIOS[1]))
        for i, k in enumerate(keys):
            if i < n_test:
                part = "test"
            elif i < n_test + n_val:
                part = "val"
            else:
                part = "train"
            out[part].extend(groups[(cls, k)])
        per_class[cls] = (n, n - n_test - n_val, n_val, n_test)

    # integrity: every source must live in exactly one split
    src_of = {}
    for part, items in out.items():
        for p in items:
            cls = p.split("/")[1]
            src = os.path.basename(p).split("___")[0].lower()
            key = (cls, src)
            if key in src_of and src_of[key] != part:
                raise SystemExit(f"LEAK: {key} in {src_of[key]} and {part}")
            src_of[key] = part

    data = {"classes": classes, "seed": SEED, "ratios": RATIOS, "splits": out}
    path = os.path.join(OUT_DIR, "split_v3.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)

    lines = []
    lines.append(f"total files: {sum(len(v) for v in out.values())}")
    lines.append(f"sources: {len(src_of)}")
    for part in ("train", "val", "test"):
        n_img = len(out[part])
        n_src = len({(p.split('/')[1], os.path.basename(p).split('___')[0].lower())
                     for p in out[part]})
        lines.append(f"{part:5s}: {n_img:6d} images, {n_src:5d} sources")
    lines.append("")
    lines.append(f"{'class':55s} {'src':>5s} {'train':>6s} {'val':>5s} {'test':>5s}")
    for cls in classes:
        n, a, b, c = per_class[cls]
        lines.append(f"{cls:55s} {n:5d} {a:6d} {b:5d} {c:5d}")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(OUT_DIR, "split_v3_summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")

    print("\nsaved:", path, f"({os.path.getsize(path)/1024/1024:.1f} MB)")


if __name__ == "__main__":
    main()
