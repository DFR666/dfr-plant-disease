import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import timm
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from dataset import get_dataloaders

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def build_model(num_classes):
    model = timm.create_model('resnet18', pretrained=False, num_classes=num_classes)
    return model.to(device)

def get_predictions(model, loader):
    """跑一遍验证集，收集所有预测结果和真实标签"""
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

def plot_confusion_matrix(cm, class_names, save_path):
    """画混淆矩阵热力图"""
    plt.figure(figsize=(20, 18))
    sns.heatmap(cm, annot=False, cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix - Baseline ResNet18")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"混淆矩阵图已保存到: {save_path}")

def find_most_confused_pairs(cm, class_names, top_k=10):
    """找出最容易混淆的类别对(排除对角线本身正确分类的情况)"""
    cm_copy = cm.copy()
    np.fill_diagonal(cm_copy, 0)  # 把对角线(正确分类)清零,只看错误

    confused_pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if cm_copy[i, j] > 0:
                confused_pairs.append((class_names[i], class_names[j], cm_copy[i, j]))

    confused_pairs.sort(key=lambda x: x[2], reverse=True)
    return confused_pairs[:top_k]

if __name__ == "__main__":
    train_loader, valid_loader, class_names = get_dataloaders()
    num_classes = len(class_names)

    model = build_model(num_classes)
    model.load_state_dict(torch.load("best_baseline_resnet18.pth", map_location=device))
    print("已加载最优baseline模型权重")

    labels, preds = get_predictions(model, valid_loader)

    # 打印详细分类报告(每个类别的Precision/Recall/F1)
    print("\n===== 详细分类报告 =====")
    report = classification_report(labels, preds, target_names=class_names, digits=4)
    print(report)

    # 保存分类报告到文本文件
    with open("classification_report_baseline.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print("分类报告已保存到: classification_report_baseline.txt")

    # 计算混淆矩阵
    cm = confusion_matrix(labels, preds)
    plot_confusion_matrix(cm, class_names, "confusion_matrix_baseline.png")

    # 找出最容易混淆的类别对
    print("\n===== 最容易混淆的类别对(Top 10)=====")
    confused_pairs = find_most_confused_pairs(cm, class_names, top_k=10)
    for true_cls, pred_cls, count in confused_pairs:
        print(f"真实: {true_cls} → 误判为: {pred_cls} | 错误数: {count}")