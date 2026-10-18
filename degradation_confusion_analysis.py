import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import timm
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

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

DEGRADE_SIZE = 112  # 换成112x112这个更温和的档位

def build_model(num_classes):
    model = timm.create_model('resnet18', pretrained=False, num_classes=num_classes)
    return model.to(device)

def get_degraded_transform(degrade_size):
    return transforms.Compose([
        transforms.Resize((degrade_size, degrade_size)),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])

def get_predictions(model, loader):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)

def plot_confusion_matrix(cm, class_names, save_path, title):
    plt.figure(figsize=(20, 18))
    sns.heatmap(cm, annot=False, cmap='Reds',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"混淆矩阵图已保存到: {save_path}")

def find_most_confused_pairs(cm, class_names, top_k=20):
    cm_copy = cm.copy()
    np.fill_diagonal(cm_copy, 0)

    confused_pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if cm_copy[i, j] > 0:
                confused_pairs.append((class_names[i], class_names[j], cm_copy[i, j]))

    confused_pairs.sort(key=lambda x: x[2], reverse=True)
    return confused_pairs[:top_k]

def analyze_confusion_by_crop(confused_pairs):
    same_crop_count = 0
    cross_crop_count = 0

    for true_cls, pred_cls, count in confused_pairs:
        true_crop = true_cls.split("___")[0]
        pred_crop = pred_cls.split("___")[0]
        if true_crop == pred_crop:
            same_crop_count += count
        else:
            cross_crop_count += count

    return same_crop_count, cross_crop_count

if __name__ == "__main__":
    transform = get_degraded_transform(DEGRADE_SIZE)
    dataset = datasets.ImageFolder(VALID_DIR, transform=transform)
    class_names = dataset.classes
    num_classes = len(class_names)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    model = build_model(num_classes)
    model.load_state_dict(torch.load("best_baseline_resnet18.pth", map_location=device))
    print(f"已加载baseline模型,测试退化尺寸: {DEGRADE_SIZE}x{DEGRADE_SIZE}\n")

    labels, preds = get_predictions(model, loader)

    accuracy = (labels == preds).mean()
    print(f"退化到{DEGRADE_SIZE}x{DEGRADE_SIZE}后的整体准确率: {accuracy:.4f}\n")

    report = classification_report(labels, preds, target_names=class_names, digits=4, zero_division=0)
    with open(f"classification_report_degraded_{DEGRADE_SIZE}.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print(f"分类报告已保存到: classification_report_degraded_{DEGRADE_SIZE}.txt")

    cm = confusion_matrix(labels, preds)
    plot_confusion_matrix(cm, class_names,
                          f"confusion_matrix_degraded_{DEGRADE_SIZE}.png",
                          f"Confusion Matrix - Baseline ResNet18 (Degraded to {DEGRADE_SIZE}x{DEGRADE_SIZE})")

    print(f"\n===== 退化到{DEGRADE_SIZE}x{DEGRADE_SIZE}后,最容易混淆的类别对(Top 20)=====")
    confused_pairs = find_most_confused_pairs(cm, class_names, top_k=20)
    for true_cls, pred_cls, count in confused_pairs:
        print(f"真实: {true_cls} → 误判为: {pred_cls} | 错误数: {count}")

    same_crop, cross_crop = analyze_confusion_by_crop(confused_pairs)
    print(f"\n===== 混淆模式分析 =====")
    print(f"同作物内部混淆(细粒度问题): {same_crop}次")
    print(f"跨作物混淆(粗粒度问题): {cross_crop}次")
    print(f"同作物混淆占比: {same_crop/(same_crop+cross_crop)*100:.1f}%")