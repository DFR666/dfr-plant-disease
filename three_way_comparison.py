import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torch.nn as nn
import timm
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from se_module import SEBlock

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set PLANT_DATA_ROOT to your local dataset folder, or edit the fallback below.
DATA_ROOT = os.environ.get(
    "PLANT_DATA_ROOT",
    r"E:\archive\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)",
)
VALID_DIR = os.path.join(DATA_ROOT, "valid")
IMG_SIZE = 224
BATCH_SIZE = 32
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
FEAT_DIM = 512
DEGRADE_SIZE = 112

BASELINE_PATHS = {
    42: "best_baseline_resnet18.pth",
    123: "best_baseline_seed123_resnet18.pth",
    2024: "best_baseline_seed2024_resnet18.pth",
}
CENTERLOSS_PATHS = {
    42: "best_centerloss_resnet18.pth",
    123: "best_centerloss_w0.003_seed123_resnet18.pth",
    2024: "best_centerloss_w0.003_seed2024_resnet18.pth",
}
SE_PATHS = {
    42: "best_se_seed42_resnet18.pth",
    123: "best_se_seed123_resnet18.pth",
    2024: "best_se_seed2024_resnet18.pth",
}

class ResNetWithFeatures(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = timm.create_model('resnet18', pretrained=False, num_classes=0)
        self.classifier = nn.Linear(FEAT_DIM, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

class ResNetWithSE(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        base = timm.create_model('resnet18', pretrained=False, num_classes=0, global_pool='')
        self.stem = nn.Sequential(base.conv1, base.bn1, base.act1, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.se1 = SEBlock(64)
        self.se2 = SEBlock(128)
        self.se3 = SEBlock(256)
        self.se4 = SEBlock(512)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.se1(x)
        x = self.layer2(x); x = self.se2(x)
        x = self.layer3(x); x = self.se3(x)
        x = self.layer4(x); x = self.se4(x)
        x = self.avgpool(x).flatten(1)
        return self.classifier(x)

def build_baseline_model(num_classes):
    model = timm.create_model('resnet18', pretrained=False, num_classes=num_classes)
    return model.to(device)

def get_transform(degrade_size=None):
    layers = [transforms.Resize((degrade_size, degrade_size))] if degrade_size else []
    layers += [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ]
    return transforms.Compose(layers)

def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
    return correct / total

if __name__ == "__main__":
    dataset_for_classes = datasets.ImageFolder(VALID_DIR)
    class_names = dataset_for_classes.classes
    num_classes = len(class_names)

    clean_dataset = datasets.ImageFolder(VALID_DIR, transform=get_transform(None))
    clean_loader = DataLoader(clean_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    degraded_dataset = datasets.ImageFolder(VALID_DIR, transform=get_transform(DEGRADE_SIZE))
    degraded_loader = DataLoader(degraded_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    results = {"Baseline": {"clean": [], "degraded": []},
               "CenterLoss": {"clean": [], "degraded": []},
               "SE": {"clean": [], "degraded": []}}

    print("===== Baseline =====")
    for seed, path in BASELINE_PATHS.items():
        model = build_baseline_model(num_classes)
        model.load_state_dict(torch.load(path, map_location=device))
        acc_clean = evaluate(model, clean_loader)
        acc_degraded = evaluate(model, degraded_loader)
        results["Baseline"]["clean"].append(acc_clean)
        results["Baseline"]["degraded"].append(acc_degraded)
        print(f"Seed {seed}: 清晰={acc_clean:.4f} | 112退化={acc_degraded:.4f}")

    print("\n===== CenterLoss =====")
    for seed, path in CENTERLOSS_PATHS.items():
        model = ResNetWithFeatures(num_classes).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        acc_clean = evaluate(model, clean_loader)
        acc_degraded = evaluate(model, degraded_loader)
        results["CenterLoss"]["clean"].append(acc_clean)
        results["CenterLoss"]["degraded"].append(acc_degraded)
        print(f"Seed {seed}: 清晰={acc_clean:.4f} | 112退化={acc_degraded:.4f}")

    print("\n===== SE Attention =====")
    for seed, path in SE_PATHS.items():
        model = ResNetWithSE(num_classes).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        acc_clean = evaluate(model, clean_loader)
        acc_degraded = evaluate(model, degraded_loader)
        results["SE"]["clean"].append(acc_clean)
        results["SE"]["degraded"].append(acc_degraded)
        print(f"Seed {seed}: 清晰={acc_clean:.4f} | 112退化={acc_degraded:.4f}")

    print("\n===== 三方汇总(均值 ± 标准差) =====")
    lines = []
    for name in ["Baseline", "CenterLoss", "SE"]:
        clean_mean = np.mean(results[name]["clean"])
        clean_std = np.std(results[name]["clean"])
        deg_mean = np.mean(results[name]["degraded"])
        deg_std = np.std(results[name]["degraded"])
        line = f"{name:<12} 清晰: {clean_mean:.4f}±{clean_std:.4f}  |  112退化: {deg_mean:.4f}±{deg_std:.4f}"
        print(line)
        lines.append(line)

    with open("three_way_comparison.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n结果已保存到: three_way_comparison.txt")