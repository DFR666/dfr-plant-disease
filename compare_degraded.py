import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torch.nn as nn
import timm
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix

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
DEGRADE_SIZE = 112
FEAT_DIM = 512

def get_degraded_transform(degrade_size):
    return transforms.Compose([
        transforms.Resize((degrade_size, degrade_size)),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])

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

def get_predictions_baseline(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)

def get_predictions_centerloss(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits, _ = model(images)
            _, preds = logits.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)

def analyze_same_crop_confusion(labels, preds, class_names):
    """统计每种作物内部的混淆总数,方便直接对比"""
    cm = confusion_matrix(labels, preds)
    crop_confusion = {}

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i == j:
                continue
            true_crop = class_names[i].split("___")[0]
            pred_crop = class_names[j].split("___")[0]
            if true_crop == pred_crop and cm[i, j] > 0:
                crop_confusion[true_crop] = crop_confusion.get(true_crop, 0) + cm[i, j]

    return crop_confusion, cm

if __name__ == "__main__":
    transform = get_degraded_transform(DEGRADE_SIZE)
    dataset = datasets.ImageFolder(VALID_DIR, transform=transform)
    class_names = dataset.classes
    num_classes = len(class_names)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # ===== Baseline =====
    print("===== 测试Baseline模型 (112x112退化) =====")
    baseline_model = build_baseline_model(num_classes)
    baseline_model.load_state_dict(torch.load("best_baseline_resnet18.pth", map_location=device))
    labels_b, preds_b = get_predictions_baseline(baseline_model, loader)
    acc_b = (labels_b == preds_b).mean()
    print(f"Baseline 准确率: {acc_b:.4f}")
    crop_confusion_b, cm_b = analyze_same_crop_confusion(labels_b, preds_b, class_names)

    # ===== Center Loss模型 =====
    print("\n===== 测试Center Loss模型 (112x112退化) =====")
    cl_model = ResNetWithFeatures(num_classes).to(device)
    cl_model.load_state_dict(torch.load("best_centerloss_resnet18.pth", map_location=device))
    labels_c, preds_c = get_predictions_centerloss(cl_model, loader)
    acc_c = (labels_c == preds_c).mean()
    print(f"Center Loss 准确率: {acc_c:.4f}")
    crop_confusion_c, cm_c = analyze_same_crop_confusion(labels_c, preds_c, class_names)

    # ===== 对比 =====
    print("\n===== 各作物内部混淆数量对比 (Baseline vs Center Loss) =====")
    all_crops = sorted(set(list(crop_confusion_b.keys()) + list(crop_confusion_c.keys())))
    for crop in all_crops:
        b_count = crop_confusion_b.get(crop, 0)
        c_count = crop_confusion_c.get(crop, 0)
        change = c_count - b_count
        change_str = f"↓{-change}" if change < 0 else (f"↑{change}" if change > 0 else "持平")
        print(f"{crop}: Baseline={b_count} → CenterLoss={c_count} ({change_str})")

    total_b = sum(crop_confusion_b.values())
    total_c = sum(crop_confusion_c.values())
    print(f"\n同作物混淆总数: Baseline={total_b} → CenterLoss={total_c}")
    print(f"整体准确率: Baseline={acc_b:.4f} → CenterLoss={acc_c:.4f}")