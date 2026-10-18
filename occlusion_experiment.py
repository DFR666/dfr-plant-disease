import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torch.nn as nn
import timm
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image
import random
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

class RandomOcclusion:
    """
    模拟遮挡:在图像上随机贴一块灰色/黑色方块,遮住一部分内容
    occlusion_ratio: 遮挡区域边长占图像边长的比例(0.2表示遮挡区域是图像的20%边长)
    固定随机种子,保证每次实验遮挡位置一致,方便公平对比
    """
    def __init__(self, occlusion_ratio, seed=42):
        self.occlusion_ratio = occlusion_ratio
        self.seed = seed
        self._call_count = 0

    def __call__(self, img):
        if self.occlusion_ratio == 0:
            return img

        img = img.copy()
        w, h = img.size
        occ_size = int(min(w, h) * self.occlusion_ratio)

        # 用固定种子+调用次数组合,让每张图的遮挡位置固定且可复现,但不同图片位置不同
        rng = random.Random(self.seed + self._call_count)
        self._call_count += 1

        x = rng.randint(0, max(0, w - occ_size))
        y = rng.randint(0, max(0, h - occ_size))

        # 用灰色块遮挡(128,128,128),避免用纯黑/纯白引入额外的极端像素值干扰
        occlusion_color = (128, 128, 128)
        for i in range(x, min(x + occ_size, w)):
            for j in range(y, min(y + occ_size, h)):
                img.putpixel((i, j), occlusion_color)

        return img

def get_occlusion_transform(occlusion_ratio):
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        RandomOcclusion(occlusion_ratio),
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

    print("===== 随机遮挡实验 =====")
    occlusion_ratios = [0, 0.2, 0.3, 0.4, 0.5]  # 0表示无遮挡(基准),0.5表示遮挡区域边长是图像边长的一半

    results = {}
    for ratio in occlusion_ratios:
        transform = get_occlusion_transform(ratio)
        dataset = datasets.ImageFolder(VALID_DIR, transform=transform)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

        acc_b = evaluate_baseline(baseline_model, loader)
        acc_c = evaluate_centerloss(cl_model, loader)
        results[ratio] = (acc_b, acc_c)
        print(f"遮挡比例={ratio}: Baseline={acc_b:.4f} | CenterLoss={acc_c:.4f} | 差距={acc_c-acc_b:+.4f}")

    # ===== 画图 =====
    plt.figure(figsize=(10, 7))
    ratios = list(results.keys())
    accs_b = [results[r][0] for r in ratios]
    accs_c = [results[r][1] for r in ratios]
    plt.plot(ratios, accs_b, marker='o', linewidth=2, markersize=8, label='Baseline')
    plt.plot(ratios, accs_c, marker='s', linewidth=2, markersize=8, label='CenterLoss')
    plt.xlabel('Occlusion Ratio', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Robustness under Random Occlusion', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("occlusion_curve.png", dpi=150)
    print("\n遮挡曲线已保存到: occlusion_curve.png")

    with open("occlusion_results.txt", "w", encoding="utf-8") as f:
        for ratio in occlusion_ratios:
            acc_b, acc_c = results[ratio]
            f.write(f"遮挡比例={ratio}: Baseline={acc_b:.4f} | CenterLoss={acc_c:.4f} | 差距={acc_c-acc_b:+.4f}\n")
    print("结果已保存到: occlusion_results.txt")