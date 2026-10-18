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

# 三组权重对应的模型文件
MODEL_PATHS = {
    "0.001": "best_centerloss_w0.001_resnet18.pth",
    "0.003": "best_centerloss_resnet18.pth",   # 之前训练的,文件名没有权重后缀
    "0.01":  "best_centerloss_w0.01_resnet18.pth",
}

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

if __name__ == "__main__":
    dataset_for_classes = datasets.ImageFolder(VALID_DIR)
    class_names = dataset_for_classes.classes
    num_classes = len(class_names)

    # 原始清晰图像的DataLoader
    from dataset import valid_transform
    clean_dataset = datasets.ImageFolder(VALID_DIR, transform=valid_transform)
    clean_loader = DataLoader(clean_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # 112退化图像的DataLoader
    degraded_transform = get_degraded_transform(DEGRADE_SIZE)
    degraded_dataset = datasets.ImageFolder(VALID_DIR, transform=degraded_transform)
    degraded_loader = DataLoader(degraded_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    print("===== Baseline (无Center Loss) =====")
    baseline_model = build_baseline_model(num_classes)
    baseline_model.load_state_dict(torch.load("best_baseline_resnet18.pth", map_location=device))
    acc_clean_base = evaluate_baseline(baseline_model, clean_loader)
    acc_degraded_base = evaluate_baseline(baseline_model, degraded_loader)
    print(f"清晰图像准确率: {acc_clean_base:.4f} | 112退化准确率: {acc_degraded_base:.4f}\n")

    results = {"baseline": (acc_clean_base, acc_degraded_base)}

    for weight_name, model_path in MODEL_PATHS.items():
        print(f"===== Center Loss 权重={weight_name} =====")
        model = ResNetWithFeatures(num_classes).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))

        acc_clean = evaluate_centerloss(model, clean_loader)
        acc_degraded = evaluate_centerloss(model, degraded_loader)
        print(f"清晰图像准确率: {acc_clean:.4f} | 112退化准确率: {acc_degraded:.4f}\n")

        results[weight_name] = (acc_clean, acc_degraded)

    # ===== 汇总表格 =====
    print("\n===== 消融实验汇总 =====")
    print(f"{'配置':<15}{'清晰图像':<12}{'112退化':<12}{'退化提升(vs baseline)':<20}")
    for name, (clean, degraded) in results.items():
        if name == "baseline":
            print(f"{name:<15}{clean:<12.4f}{degraded:<12.4f}{'--':<20}")
        else:
            improvement = degraded - acc_degraded_base
            print(f"{'w='+name:<15}{clean:<12.4f}{degraded:<12.4f}{improvement:+.4f}")

    # 保存到文件
    with open("ablation_results.txt", "w", encoding="utf-8") as f:
        f.write(f"{'配置':<15}{'清晰图像':<12}{'112退化':<12}{'退化提升(vs baseline)':<20}\n")
        for name, (clean, degraded) in results.items():
            if name == "baseline":
                f.write(f"{name:<15}{clean:<12.4f}{degraded:<12.4f}{'--':<20}\n")
            else:
                improvement = degraded - acc_degraded_base
                f.write(f"{'w='+name:<15}{clean:<12.4f}{degraded:<12.4f}{improvement:+.4f}\n")
    print("\n结果已保存到: ablation_results.txt")