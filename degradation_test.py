import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import timm
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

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

def build_model(num_classes):
    model = timm.create_model('resnet18', pretrained=False, num_classes=num_classes)
    return model.to(device)

def get_degraded_transform(degrade_size):
    """
    先缩小到degrade_size,再放大回224,模拟低分辨率/模糊拍摄
    degrade_size越小,退化越严重
    """
    return transforms.Compose([
        transforms.Resize((degrade_size, degrade_size)),  # 先缩小,丢失细节
        transforms.Resize((IMG_SIZE, IMG_SIZE)),           # 再放大回原尺寸(此时已经模糊)
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])

def evaluate_on_degraded(model, degrade_size, class_names):
    transform = get_degraded_transform(degrade_size)
    dataset = datasets.ImageFolder(VALID_DIR, transform=transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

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

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    accuracy = (all_preds == all_labels).mean()

    return accuracy, all_labels, all_preds

if __name__ == "__main__":
    # 先拿到类别名(跟训练时顺序一致)
    dataset_for_classes = datasets.ImageFolder(VALID_DIR)
    class_names = dataset_for_classes.classes
    num_classes = len(class_names)

    model = build_model(num_classes)
    model.load_state_dict(torch.load("best_baseline_resnet18.pth", map_location=device))
    print("已加载baseline模型\n")

    # 测试不同退化程度: 224(原始,无退化) -> 112 -> 56 -> 28 -> 14
    degrade_sizes = [224, 112, 56, 28, 14]

    results = {}
    for size in degrade_sizes:
        print(f"===== 测试退化尺寸: {size}x{size} (先缩小到此尺寸再放大回224) =====")
        acc, labels, preds = evaluate_on_degraded(model, size, class_names)
        results[size] = acc
        print(f"准确率: {acc:.4f}\n")

    print("\n===== 汇总结果 =====")
    for size, acc in results.items():
        degrade_desc = "原始(无退化)" if size == 224 else f"退化到{size}x{size}"
        print(f"{degrade_desc}: 准确率 = {acc:.4f}")