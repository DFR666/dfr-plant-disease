# -*- coding: utf-8 -*-
r"""
Train one model on the source-grouped split (revision_v3).

Models
    baseline   ResNet18 + cross-entropy
    centerloss ResNet18 + CE + Center Loss (lambda=0.003)
    se         ResNet18 with SE blocks in all four stages
    augmix     baseline + AugMix on top of the same base augmentation
    resaug     baseline + random resolution augmentation

Everything except the model/augmentation is held fixed: Adam lr=1e-4,
batch 32, 20 epochs, same base augmentation, checkpoint chosen on the new
validation split only.

Usage
    E:\Anaconda3\envs\plantdisease\python.exe 02_train.py --model baseline --seed 42
    ... --epochs 1            # smoke test
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import io
import sys
import csv
import json
import time
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import timm

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get(
    "PLANT_DATA_ROOT",
    r"E:\archive\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)")
SPLIT = os.path.join(OUT, "split_v3.json")
RUNS = os.path.join(OUT, "runs")
os.makedirs(RUNS, exist_ok=True)

IMG = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
FEAT_DIM = 512


class SplitDataset(Dataset):
    def __init__(self, paths, classes, transform):
        self.paths = paths
        self.classes = classes
        self.transform = transform
        self.labels = [classes.index(p.split("/")[1]) for p in paths]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(os.path.join(ROOT, self.paths[i])) as im:
            img = im.convert("RGB")
        return self.transform(img), self.labels[i]


class RandomResolution:
    """Random low-resolution pass, resolution restored to 224 (degradation augmentation)."""

    def __init__(self, sizes=(56, 112, 168), p=0.5):
        self.sizes = sizes
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            s = random.choice(self.sizes)
            img = img.resize((s, s), Image.BILINEAR).resize((IMG, IMG), Image.BILINEAR)
        return img


def build_transforms(model):
    base = [transforms.Resize((IMG, IMG)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)]
    if model == "augmix":
        base.append(transforms.AugMix(severity=3, mixture_width=3, chain_depth=-1,
                                      alpha=1.0, all_ops=True))
    elif model == "resaug":
        base.append(RandomResolution())
    base += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    train_tf = transforms.Compose(base)
    val_tf = transforms.Compose([transforms.Resize((IMG, IMG)),
                                 transforms.ToTensor(),
                                 transforms.Normalize(MEAN, STD)])
    return train_tf, val_tf


# ---------------- models ----------------
class ResNetWithFeatures(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = timm.create_model("resnet18", pretrained=True, num_classes=0)
        self.classifier = nn.Linear(FEAT_DIM, num_classes)

    def forward(self, x):
        f = self.backbone(x)
        return self.classifier(f), f


class CenterLoss(nn.Module):
    def __init__(self, num_classes, feat_dim):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))

    def forward(self, features, labels):
        return ((features - self.centers[labels]) ** 2).sum(dim=1).mean()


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
        base = timm.create_model("resnet18", pretrained=True, num_classes=0, global_pool="")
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


def build_model(name, num_classes):
    if name == "se":
        return ResNetWithSE(num_classes)
    if name == "centerloss":
        return ResNetWithFeatures(num_classes)
    return timm.create_model("resnet18", pretrained=True, num_classes=num_classes)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, opts, train=True, scaler=None, center=None, max_batches=None):
    model.train(train)
    ce = opts["ce"]
    total, correct, loss_sum = 0, 0, 0.0
    center_opt = opts.get("center_opt")
    for step, (x, y) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        x = x.cuda(non_blocking=True)
        y = y.cuda(non_blocking=True)
        with torch.set_grad_enabled(train):
            with torch.autocast("cuda", enabled=scaler is not None):
                out = model(x)
                if isinstance(out, tuple):
                    logits, feats = out
                    feats = feats.float()
                else:
                    logits, feats = out, None
                loss = ce(logits, y)
                if center is not None:
                    cl = center(feats, y)
                    loss = loss + opts["lambda"] * cl
        if train:
            opts["opt"].zero_grad(set_to_none=True)
            if center_opt is not None:
                center_opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opts["opt"])
                if center_opt is not None:
                    scaler.step(center_opt)
                scaler.update()
            else:
                loss.backward()
                opts["opt"].step()
                if center_opt is not None:
                    center_opt.step()
        loss_sum += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return loss_sum / total, correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["baseline", "centerloss", "se", "augmix", "resaug"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--center-weight", type=float, default=0.003)
    ap.add_argument("--center-lr", type=float, default=0.5)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="run a few batches and exit, to validate model/data/AMP")
    ap.add_argument("--run-name", default=None,
                    help="custom output tag, e.g. cl_w0.01_seed42")
    args = ap.parse_args()

    tag = args.run_name or f"{args.model}_seed{args.seed}"
    best_path = os.path.join(RUNS, tag + "_best.pth")
    done_path = os.path.join(RUNS, tag + "_done.json")
    if os.path.exists(done_path) and not args.force:
        print(f"[skip] {tag} already done -> {done_path}")
        return

    with open(SPLIT, encoding="utf-8") as f:
        sp = json.load(f)
    classes = sp["classes"]
    num_classes = len(classes)

    seed_all(args.seed)
    torch.backends.cudnn.benchmark = False

    train_tf, val_tf = build_transforms(args.model)
    train_ds = SplitDataset(sp["splits"]["train"], classes, train_tf)
    val_ds = SplitDataset(sp["splits"]["val"], classes, val_tf)
    print(f"{tag}: train {len(train_ds)} / val {len(val_ds)} images, {num_classes} classes")

    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, generator=g,
                              num_workers=args.workers, pin_memory=True,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    model = build_model(args.model, num_classes).cuda()
    ce = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=args.lr)
    scaler = None if args.no_amp else torch.amp.GradScaler("cuda")

    center, center_opt = None, None
    if args.model == "centerloss":
        center = CenterLoss(num_classes, FEAT_DIM).cuda()
        center_opt = optim.SGD(center.parameters(), lr=args.center_lr)

    opts = {"ce": ce, "opt": opt, "center_opt": center_opt, "lambda": args.center_weight}

    if args.smoke:
        print(f"[smoke] {tag}: 3 train batches + 2 val batches ...")
        run_epoch(model, train_loader, opts, True, scaler, center, max_batches=3)
        run_epoch(model, val_loader, opts, False, None, None, max_batches=2)
        print(f"[smoke] {tag}: OK")
        return

    best_acc, best_epoch = 0.0, -1
    csv_path = os.path.join(RUNS, tag + ".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"])
        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = run_epoch(model, train_loader, opts, True, scaler, center)
            va_loss, va_acc = run_epoch(model, val_loader, opts, False, None, None)
            dt = time.time() - t0
            star = ""
            if va_acc > best_acc:
                best_acc, best_epoch = va_acc, ep
                state = model.state_dict()
                if center is not None:
                    state = {**state, "center.centers": center.centers}
                torch.save(state, best_path)
                star = "  *best"
            print(f"epoch {ep:02d}/{args.epochs} train {tr_acc:.4f} val {va_acc:.4f} ({dt:.0f}s){star}")
            w.writerow([ep, f"{tr_loss:.6f}", f"{tr_acc:.6f}", f"{va_loss:.6f}", f"{va_acc:.6f}", f"{dt:.1f}"])
            cf.flush()

    with open(done_path, "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "seed": args.seed, "epochs": args.epochs,
                   "tag": tag, "center_weight": args.center_weight,
                   "best_val_acc": best_acc, "best_epoch": best_epoch,
                   "checkpoint": best_path}, f, indent=2)
    print(f"[done] {tag} best val {best_acc:.4f} @ epoch {best_epoch} -> {best_path}")


if __name__ == "__main__":
    main()
