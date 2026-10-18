import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ===== 路径配置（跟explore_data.py保持一致）=====
# Set PLANT_DATA_ROOT to your local dataset folder, or edit the fallback below.
DATA_ROOT = os.environ.get(
    "PLANT_DATA_ROOT",
    r"E:\archive\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)",
)
TRAIN_DIR = os.path.join(DATA_ROOT, "train")
VALID_DIR = os.path.join(DATA_ROOT, "valid")

# ===== 图像预处理参数 =====
IMG_SIZE = 224  # ResNet标准输入尺寸
BATCH_SIZE = 32  # 4060显存下，ResNet18用32没问题，如果显存不足可以调小到16

# ImageNet预训练模型的标准归一化参数(必须用这个,因为要用预训练权重)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# ===== 训练集变换：包含数据增强 =====
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

# ===== 验证集变换：只做resize+标准化,不做增强 =====
valid_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

def get_dataloaders():
    """构建训练集和验证集的DataLoader"""
    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    valid_dataset = datasets.ImageFolder(VALID_DIR, transform=valid_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=4, pin_memory=True
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=4, pin_memory=True
    )

    return train_loader, valid_loader, train_dataset.classes

if __name__ == "__main__":
    # 测试一下能否正常加载
    train_loader, valid_loader, class_names = get_dataloaders()
    print(f"类别数: {len(class_names)}")
    print(f"训练集batch数: {len(train_loader)}")
    print(f"验证集batch数: {len(valid_loader)}")

    # 取一个batch看看形状对不对
    images, labels = next(iter(train_loader))
    print(f"图片batch形状: {images.shape}")  # 应该是 [32, 3, 224, 224]
    print(f"标签batch形状: {labels.shape}")  # 应该是 [32]
    print(f"标签示例: {labels[:5]}")