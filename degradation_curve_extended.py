import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torch.nn as nn
import timm
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image, ImageFilter, ImageEnhance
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

# ===== 自定义退化变换 =====
class MotionBlur:
    """模拟运动模糊:用高斯模糊近似(PIL没有原生运动模糊,高斯模糊是常用的简化替代)"""
    def __init__(self, radius):
        self.radius = radius

    def __call__(self, img):
        return img.filter(ImageFilter.GaussianBlur(radius=self.radius))

class BrightnessShift:
    """模拟光照变化:调整亮度"""
    def __init__(self, factor):
        self.factor = factor  # <1变暗,>1变亮

    def __call__(self, img):
        enhancer = ImageEnhance.Brightness(img)
        return enhancer.enhance(self.factor)

def get_motion_blur_transform(radius):
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        MotionBlur(radius),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])

def get_brightness_transform(factor):
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        BrightnessShift(factor),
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
            logits = model(images)
            _, preds = logits.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
    return correct / total

if __name__ == "__main__":
    dataset_for_classes = datasets.ImageFolder(VALID_DIR)
    class_names = dataset_for_classes.classes
    num_classes = len(class_names)

    baseline_model = build_baseline_model(num_classes)
    baseline_model.load_state_dict(torch.load("best_baseline_resnet18.pth", map_location=device))

    cl_model = ResNetWithFeatures(num_classes).to(device)
    cl_model.load_state_dict(torch.load("best_centerloss_resnet18.pth", map_location=device))

    results = {"motion_blur": {}, "brightness": {}}

    # ===== 运动模糊实验 =====
    print("===== 运动模糊(高斯模糊近似)实验 =====")
    blur_radii = [0, 2, 4, 6, 8]  # 0表示无模糊(基准)
    for radius in blur_radii:
        transform = get_motion_blur_transform(radius)
        dataset = datasets.ImageFolder(VALID_DIR, transform=transform)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

        acc_b = evaluate_baseline(baseline_model, loader)
        acc_c = evaluate_centerloss(cl_model, loader)
        results["motion_blur"][radius] = (acc_b, acc_c)
        print(f"模糊半径={radius}: Baseline={acc_b:.4f} | CenterLoss={acc_c:.4f} | 差距={acc_c-acc_b:+.4f}")

    # ===== 光照变化实验 =====
    print("\n===== 光照变化实验 =====")
    brightness_factors = [1.0, 0.7, 0.5, 0.3, 1.5, 1.8]  # 1.0是原始亮度,其余是变暗/变亮
    for factor in brightness_factors:
        transform = get_brightness_transform(factor)
        dataset = datasets.ImageFolder(VALID_DIR, transform=transform)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

        acc_b = evaluate_baseline(baseline_model, loader)
        acc_c = evaluate_centerloss(cl_model, loader)
        results["brightness"][factor] = (acc_b, acc_c)
        print(f"亮度系数={factor}: Baseline={acc_b:.4f} | CenterLoss={acc_c:.4f} | 差距={acc_c-acc_b:+.4f}")

    # ===== 画图:运动模糊曲线 =====
    plt.figure(figsize=(10, 7))
    radii = list(results["motion_blur"].keys())
    accs_b = [results["motion_blur"][r][0] for r in radii]
    accs_c = [results["motion_blur"][r][1] for r in radii]
    plt.plot(radii, accs_b, marker='o', linewidth=2, markersize=8, label='Baseline')
    plt.plot(radii, accs_c, marker='s', linewidth=2, markersize=8, label='CenterLoss')
    plt.xlabel('Blur Radius', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Robustness under Motion Blur', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("motion_blur_curve.png", dpi=150)
    print("\n运动模糊曲线已保存到: motion_blur_curve.png")

    # ===== 画图:光照变化曲线 =====
    plt.figure(figsize=(10, 7))
    factors = list(results["brightness"].keys())
    accs_b = [results["brightness"][f][0] for f in factors]
    accs_c = [results["brightness"][f][1] for f in factors]
    # 按亮度系数排序,方便画图顺序合理
    sorted_idx = np.argsort(factors)
    factors_sorted = [factors[i] for i in sorted_idx]
    accs_b_sorted = [accs_b[i] for i in sorted_idx]
    accs_c_sorted = [accs_c[i] for i in sorted_idx]
    plt.plot(factors_sorted, accs_b_sorted, marker='o', linewidth=2, markersize=8, label='Baseline')
    plt.plot(factors_sorted, accs_c_sorted, marker='s', linewidth=2, markersize=8, label='CenterLoss')
    plt.xlabel('Brightness Factor (1.0 = original)', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Robustness under Brightness Variation', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("brightness_curve.png", dpi=150)
    print("光照变化曲线已保存到: brightness_curve.png")

    # ===== 保存所有数据 =====
    with open("extended_degradation_results.txt", "w", encoding="utf-8") as f:
        f.write("===== 运动模糊实验 =====\n")
        for radius in blur_radii:
            acc_b, acc_c = results["motion_blur"][radius]
            f.write(f"模糊半径={radius}: Baseline={acc_b:.4f} | CenterLoss={acc_c:.4f} | 差距={acc_c-acc_b:+.4f}\n")
        f.write("\n===== 光照变化实验 =====\n")
        for factor in brightness_factors:
            acc_b, acc_c = results["brightness"][factor]
            f.write(f"亮度系数={factor}: Baseline={acc_b:.4f} | CenterLoss={acc_c:.4f} | 差距={acc_c-acc_b:+.4f}\n")
    print("\n所有结果已保存到: extended_degradation_results.txt")