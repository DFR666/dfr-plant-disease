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

def get_degraded_transform(degrade_size):
    return transforms.Compose([
        transforms.Resize((degrade_size, degrade_size)),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])

if __name__ == "__main__":
    transform = get_degraded_transform(DEGRADE_SIZE)
    dataset = datasets.ImageFolder(VALID_DIR, transform=transform)
    class_names = dataset.classes
    num_classes = len(class_names)
    # 用不shuffle的loader,方便对应回原始文件路径
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    baseline_model = build_baseline_model(num_classes)
    baseline_model.load_state_dict(torch.load("best_baseline_resnet18.pth", map_location=device))
    baseline_model.eval()

    cl_model = ResNetWithFeatures(num_classes).to(device)
    cl_model.load_state_dict(torch.load("best_centerloss_resnet18.pth", map_location=device))
    cl_model.eval()

    diff_samples = []  # 存 (图片索引, 真实类别, baseline预测, centerloss预测)

    idx_counter = 0
    with torch.no_grad():
        for images, labels in loader:
            images_gpu = images.to(device)
            labels_gpu = labels.to(device)

            out_base = baseline_model(images_gpu)
            _, pred_base = out_base.max(1)

            out_cl = cl_model(images_gpu)
            _, pred_cl = out_cl.max(1)

            for i in range(len(labels)):
                true_label = labels[i].item()
                p_base = pred_base[i].item()
                p_cl = pred_cl[i].item()

                # 只关心: baseline错了,但centerloss对了 的样本
                # 并且优先关注番茄类别(细粒度问题最集中的地方)
                if p_base != true_label and p_cl == true_label:
                    true_class_name = class_names[true_label]
                    if "Tomato" in true_class_name:  # 优先番茄类
                        diff_samples.append({
                            "idx": idx_counter,
                            "true_class": true_class_name,
                            "baseline_pred": class_names[p_base],
                            "file_path": dataset.samples[idx_counter][0]  # 原始文件路径
                        })

                idx_counter += 1

    print(f"共找到 {len(diff_samples)} 个'baseline错,CenterLoss对'的番茄类别样本\n")

    # 打印前20个,方便挑选
    for s in diff_samples[:20]:
        print(f"真实类别: {s['true_class']}")
        print(f"  Baseline误判为: {s['baseline_pred']}")
        print(f"  文件路径: {s['file_path']}")
        print()