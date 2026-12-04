# -*- coding: utf-8 -*-
r"""
Evaluate every trained checkpoint on the independent test split under all
degradation conditions, and store per-image predictions for later tests.

Conditions (18):
    clean, res112, res56, res28, res14,
    blur2, blur4, blur6, blur8,
    bright0.7, bright0.5, bright0.3, bright1.5, bright1.8,
    occ0.2, occ0.3, occ0.4, occ0.5

Outputs:
    results/labels.npy
    results/parts/<tag>__<condition>.npy     (int16 predictions, resumable)
    results/eval_summary.json                (accuracy table)

Run:
    E:\Anaconda3\envs\plantdisease\python.exe 03_evaluate.py
    ... 03_evaluate.py --models baseline,centerloss --seeds 42,123
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import io
import sys
import json
import glob
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import random
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageFilter, ImageEnhance
import timm

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get(
    "PLANT_DATA_ROOT",
    r"E:\archive\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)")
RES = os.path.join(OUT, "results")
PARTS = os.path.join(RES, "parts")
os.makedirs(PARTS, exist_ok=True)

IMG = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
FEAT_DIM = 512

CONDITIONS = [
    ("clean", None, None),
    ("res112", "res", 112), ("res56", "res", 56),
    ("res28", "res", 28), ("res14", "res", 14),
    ("blur2", "blur", 2), ("blur4", "blur", 4),
    ("blur6", "blur", 6), ("blur8", "blur", 8),
    ("bright0.7", "bright", 0.7), ("bright0.5", "bright", 0.5),
    ("bright0.3", "bright", 0.3), ("bright1.5", "bright", 1.5),
    ("bright1.8", "bright", 1.8),
    ("occ0.2", "occ", 0.2), ("occ0.3", "occ", 0.3),
    ("occ0.4", "occ", 0.4), ("occ0.5", "occ", 0.5),
]

TF = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def occlude(img, ratio, idx):
    p = int(IMG * ratio)
    if p <= 0:
        return img
    rng = random.Random(97531 + idx * 1000 + int(ratio * 100))
    x = rng.randint(0, IMG - p)
    y = rng.randint(0, IMG - p)
    arr = np.array(img)
    arr[y:y + p, x:x + p] = 128
    return Image.fromarray(arr)


class TestDS(Dataset):
    def __init__(self, paths, labels, kind, param):
        self.paths, self.labels, self.kind, self.param = paths, labels, kind, param

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(os.path.join(ROOT, self.paths[i])) as im:
            img = im.convert("RGB")
        if self.kind == "res":
            img = img.resize((self.param, self.param), Image.BILINEAR)
            img = img.resize((IMG, IMG), Image.BILINEAR)
        else:
            img = img.resize((IMG, IMG), Image.BILINEAR)
            if self.kind == "blur":
                img = img.filter(ImageFilter.GaussianBlur(self.param))
            elif self.kind == "bright":
                img = ImageEnhance.Brightness(img).enhance(self.param)
            elif self.kind == "occ":
                img = occlude(img, self.param, i)
        return TF(img)


# ---------------- model definitions (must match 02_train.py) ----------------
class ResNetWithFeatures(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = timm.create_model("resnet18", pretrained=False, num_classes=0)
        self.classifier = nn.Linear(FEAT_DIM, num_classes)

    def forward(self, x):
        return self.classifier(self.backbone(x))


class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction), nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel), nn.Sigmoid())

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        return x * self.fc(y).view(b, c, 1, 1)


class ResNetWithSE(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        base = timm.create_model("resnet18", pretrained=False, num_classes=0, global_pool="")
        self.stem = nn.Sequential(base.conv1, base.bn1, base.act1, base.maxpool)
        self.layer1, self.layer2 = base.layer1, base.layer2
        self.layer3, self.layer4 = base.layer3, base.layer4
        self.se1, self.se2, self.se3, self.se4 = (SEBlock(64), SEBlock(128),
                                                  SEBlock(256), SEBlock(512))
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.se1(self.layer1(x))
        x = self.se2(self.layer2(x))
        x = self.se3(self.layer3(x))
        x = self.se4(self.layer4(x))
        return self.classifier(self.avgpool(x).flatten(1))


def load_checkpoint(model_name, path, num_classes):
    if model_name == "centerloss":
        model = ResNetWithFeatures(num_classes)
    elif model_name == "se":
        model = ResNetWithSE(num_classes)
    else:
        model = timm.create_model("resnet18", pretrained=False, num_classes=num_classes)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = {k: v for k, v in sd.items() if not k.startswith("center.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{path}: missing={missing[:3]} unexpected={unexpected[:3]}")
    return model.eval()


def discover(args):
    models = args.models.split(",") if args.models else None
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    found = []
    for f in sorted(glob.glob(os.path.join(OUT, "runs", "*_done.json"))):
        d = json.load(open(f, encoding="utf-8"))
        if models and d["model"] not in models:
            continue
        if seeds and d["seed"] not in seeds:
            continue
        tag = d.get("tag") or f"{d['model']}_seed{d['seed']}"
        ckpt = d.get("checkpoint") or os.path.join(OUT, "runs", f"{tag}_best.pth")
        if os.path.exists(ckpt):
            found.append((tag, d["model"], ckpt))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None, help="comma list, e.g. baseline,centerloss")
    ap.add_argument("--seeds", default=None, help="comma list, e.g. 42,123")
    ap.add_argument("--conditions", default=None, help="comma list of condition names")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    with open(os.path.join(OUT, "split_v3.json"), encoding="utf-8") as f:
        sp = json.load(f)
    classes = sp["classes"]
    num_classes = len(classes)
    test_paths = sp["splits"]["test"]
    labels = np.array([classes.index(p.split("/")[1]) for p in test_paths], dtype=np.int16)
    np.save(os.path.join(RES, "labels.npy"), labels)
    print(f"test images: {len(test_paths)}, classes: {num_classes}")

    conds = CONDITIONS
    if args.conditions:
        want = set(args.conditions.split(","))
        conds = [c for c in CONDITIONS if c[0] in want]
        if len(conds) != len(want):
            print("unknown conditions:", want - {c[0] for c in conds})

    found = discover(args)
    if not found:
        print("no checkpoints found")
        return
    print(f"checkpoints: {len(found)}")

    print("loading models ...")
    loaded = []
    for tag, name, ckpt in found:
        loaded.append((tag, load_checkpoint(name, ckpt, num_classes).cuda()))
    print("models loaded")

    summary_path = os.path.join(RES, "eval_summary.json")
    summary = {}
    if os.path.exists(summary_path):
        summary = json.load(open(summary_path, encoding="utf-8"))

    t_start = time.time()
    for ci, (cname, kind, param) in enumerate(conds, 1):
        need = [t for t, _ in loaded
                if not os.path.exists(os.path.join(PARTS, f"{t}__{cname}.npy"))]
        if not need:
            print(f"[skip] {cname} (all done)")
            continue
        ds = TestDS(test_paths, labels, kind, param)
        loader = DataLoader(ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, pin_memory=True)
        t0 = time.time()
        preds = {t: np.zeros(len(test_paths), dtype=np.int16) for t in need}
        pos = 0
        with torch.no_grad():
            for x in loader:
                x = x.cuda(non_blocking=True)
                with torch.autocast("cuda"):
                    for t, m in loaded:
                        if t not in preds:
                            continue
                        logits = m(x)
                        preds[t][pos:pos + x.size(0)] = logits.argmax(1).cpu().numpy()
                pos += x.size(0)
        for t in need:
            np.save(os.path.join(PARTS, f"{t}__{cname}.npy"), preds[t])
            acc = float((preds[t] == labels).mean())
            summary.setdefault(t, {})[cname] = acc
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        dt = time.time() - t0
        accs = " ".join(f"{t.split('_seed')[0]}={summary[t][cname]:.4f}" for t in need[:4])
        print(f"[{ci}/{len(conds)}] {cname:10s} {dt:6.0f}s  {accs}"
              + (f" ... ({len(need)} models)" if len(need) > 4 else ""))

    print(f"\nfinished in {(time.time() - t_start)/60:.1f} min")
    print("summary:", summary_path)
    for t in sorted(summary):
        print(f"  {t:24s} clean={summary[t].get('clean', float('nan')):.4f} "
              f"res112={summary[t].get('res112', float('nan')):.4f}")


if __name__ == "__main__":
    main()
