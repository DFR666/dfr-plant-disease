import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torch.nn as nn
import timm
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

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

class ResNetWithFeatures(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = timm.create_model('resnet18', pretrained=False, num_classes=0)
        self.classifier = nn.Linear(FEAT_DIM, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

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

def evaluate(model, loader, is_centerloss):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            if is_centerloss:
                logits = outputs
            else:
                logits = outputs
            _, preds = logits.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
    return correct / total

if __name__ == "__main__":
    dataset_for_classes = datasets.ImageFolder(VALID_DIR)
    class_names = dataset_for_classes.classes
    num_classes = len(class_names)

    # 清晰图像和112退化图像的loader各准备一份
    clean_dataset = datasets.ImageFolder(VALID_DIR, transform=get_transform(None))
    clean_loader = DataLoader(clean_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    degraded_dataset = datasets.ImageFolder(VALID_DIR, transform=get_transform(DEGRADE_SIZE))
    degraded_loader = DataLoader(degraded_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    baseline_clean_accs = []
    baseline_degraded_accs = []
    centerloss_clean_accs = []
    centerloss_degraded_accs = []

    print("===== Baseline 三个种子 =====")
    for seed, path in BASELINE_PATHS.items():
        model = build_baseline_model(num_classes)
        model.load_state_dict(torch.load(path, map_location=device))
        acc_clean = evaluate(model, clean_loader, is_centerloss=False)
        acc_degraded = evaluate(model, degraded_loader, is_centerloss=False)
        baseline_clean_accs.append(acc_clean)
        baseline_degraded_accs.append(acc_degraded)
        print(f"Seed {seed}: 清晰={acc_clean:.4f} | 112退化={acc_degraded:.4f}")

    print("\n===== CenterLoss(w=0.003) 三个种子 =====")
    for seed, path in CENTERLOSS_PATHS.items():
        model = ResNetWithFeatures(num_classes).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        acc_clean = evaluate(model, clean_loader, is_centerloss=True)
        acc_degraded = evaluate(model, degraded_loader, is_centerloss=True)
        centerloss_clean_accs.append(acc_clean)
        centerloss_degraded_accs.append(acc_degraded)
        print(f"Seed {seed}: 清晰={acc_clean:.4f} | 112退化={acc_degraded:.4f}")

    # ===== 汇总统计 =====
    print("\n===== 汇总(均值 ± 标准差) =====")
    print(f"Baseline    清晰图像: {np.mean(baseline_clean_accs):.4f} ± {np.std(baseline_clean_accs):.4f}")
    print(f"Baseline    112退化:  {np.mean(baseline_degraded_accs):.4f} ± {np.std(baseline_degraded_accs):.4f}")
    print(f"CenterLoss  清晰图像: {np.mean(centerloss_clean_accs):.4f} ± {np.std(centerloss_clean_accs):.4f}")
    print(f"CenterLoss  112退化:  {np.mean(centerloss_degraded_accs):.4f} ± {np.std(centerloss_degraded_accs):.4f}")

    improvement_mean = np.mean(centerloss_degraded_accs) - np.mean(baseline_degraded_accs)
    print(f"\n112退化场景下平均提升: {improvement_mean:+.4f}")

    with open("multi_seed_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"Baseline    清晰图像: {np.mean(baseline_clean_accs):.4f} ± {np.std(baseline_clean_accs):.4f}\n")
        f.write(f"Baseline    112退化:  {np.mean(baseline_degraded_accs):.4f} ± {np.std(baseline_degraded_accs):.4f}\n")
        f.write(f"CenterLoss  清晰图像: {np.mean(centerloss_clean_accs):.4f} ± {np.std(centerloss_clean_accs):.4f}\n")
        f.write(f"CenterLoss  112退化:  {np.mean(centerloss_degraded_accs):.4f} ± {np.std(centerloss_degraded_accs):.4f}\n")
        f.write(f"\n112退化场景下平均提升: {improvement_mean:+.4f}\n")
    print("\n结果已保存到: multi_seed_summary.txt")