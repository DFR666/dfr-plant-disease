import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torch.nn as nn
import timm
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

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

DEGRADE_SIZES = [224, 112, 56, 28, 14]

class ResNetWithFeatures(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = timm.create_model('resnet18', pretrained=False, num_classes=0)
        self.classifier = nn.Linear(FEAT_DIM, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits, features

def build_baseline_model(num_classes):
    model = timm.create_model('resnet18', pretrained=False, num_classes=num_classes)
    return model.to(device)

def get_degraded_transform(degrade_size):
    return transforms.Compose([
        transforms.Resize((degrade_size, degrade_size)),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])

def evaluate_baseline(model, loader):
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

def evaluate_centerloss(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits, _ = model(images)
            _, preds = logits.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
    return correct / total

if __name__ == "__main__":
    # 先拿类别数
    dataset_for_classes = datasets.ImageFolder(VALID_DIR)
    class_names = dataset_for_classes.classes
    num_classes = len(class_names)

    # 加载两个模型
    baseline_model = build_baseline_model(num_classes)
    baseline_model.load_state_dict(torch.load("best_baseline_resnet18.pth", map_location=device))

    cl_model = ResNetWithFeatures(num_classes).to(device)
    cl_model.load_state_dict(torch.load("best_centerloss_resnet18.pth", map_location=device))

    baseline_accs = []
    centerloss_accs = []

    for size in DEGRADE_SIZES:
        print(f"===== 测试退化尺寸: {size}x{size} =====")
        transform = get_degraded_transform(size)
        dataset = datasets.ImageFolder(VALID_DIR, transform=transform)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

        acc_b = evaluate_baseline(baseline_model, loader)
        acc_c = evaluate_centerloss(cl_model, loader)

        baseline_accs.append(acc_b)
        centerloss_accs.append(acc_c)

        print(f"Baseline: {acc_b:.4f} | Center Loss: {acc_c:.4f} | 差距: {acc_c - acc_b:+.4f}\n")

    # ===== 汇总打印 =====
    print("\n===== 汇总结果 =====")
    print(f"{'退化尺寸':<12}{'Baseline':<12}{'CenterLoss':<12}{'提升':<10}")
    for size, acc_b, acc_c in zip(DEGRADE_SIZES, baseline_accs, centerloss_accs):
        print(f"{size:<12}{acc_b:<12.4f}{acc_c:<12.4f}{acc_c-acc_b:+.4f}")

    # ===== 画对比曲线图 =====
    plt.figure(figsize=(10, 7))
    plt.plot(DEGRADE_SIZES, baseline_accs, marker='o', linewidth=2, markersize=8, label='Baseline (ResNet18)')
    plt.plot(DEGRADE_SIZES, centerloss_accs, marker='s', linewidth=2, markersize=8, label='ResNet18 + Center Loss')
    plt.xlabel('Degradation Size (pixels)', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Robustness Comparison under Image Degradation', fontsize=14)
    plt.gca().invert_xaxis()  # 让退化程度从轻到重顺着看(224在左,14在右更符合"退化加重"的直觉,这里反转x轴)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("degradation_curve_comparison.png", dpi=150)
    print("\n对比曲线图已保存到: degradation_curve_comparison.png")

    # ===== 保存原始数据,方便论文里直接引用 =====
    with open("degradation_curve_data.txt", "w", encoding="utf-8") as f:
        f.write(f"{'退化尺寸':<12}{'Baseline':<12}{'CenterLoss':<12}{'提升':<10}\n")
        for size, acc_b, acc_c in zip(DEGRADE_SIZES, baseline_accs, centerloss_accs):
            f.write(f"{size:<12}{acc_b:<12.4f}{acc_c:<12.4f}{acc_c-acc_b:+.4f}\n")
    print("原始数据已保存到: degradation_curve_data.txt")