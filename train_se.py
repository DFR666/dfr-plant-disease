import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import sys
import torch
import torch.nn as nn
import torch.optim as optim
import timm
import time
from dataset import get_dataloaders
from se_module import SEBlock

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

NUM_EPOCHS = 20
LEARNING_RATE = 0.0001
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42

print(f"当前随机种子: {SEED}")
torch.manual_seed(SEED)

class ResNetWithSE(nn.Module):
    """
    在ResNet18的每个stage(layer1-layer4)输出后插入SE模块
    """
    def __init__(self, num_classes):
        super().__init__()
        base = timm.create_model('resnet18', pretrained=True, num_classes=0, global_pool='')
        # base现在输出的是最后一层卷积特征图,不含全局池化和分类头

        self.stem = nn.Sequential(base.conv1, base.bn1, base.act1, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        # SE模块的通道数需要跟每层输出通道数匹配(ResNet18: 64,128,256,512)
        self.se1 = SEBlock(64)
        self.se2 = SEBlock(128)
        self.se3 = SEBlock(256)
        self.se4 = SEBlock(512)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.se1(x)
        x = self.layer2(x); x = self.se2(x)
        x = self.layer3(x); x = self.se3(x)
        x = self.layer4(x); x = self.se4(x)
        x = self.avgpool(x).flatten(1)
        logits = self.classifier(x)
        return logits

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total

def validate(model, loader, criterion):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
    return running_loss / total, correct / total

if __name__ == "__main__":
    train_loader, valid_loader, class_names = get_dataloaders()
    num_classes = len(class_names)

    model = ResNetWithSE(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0
    save_path = f"best_se_seed{SEED}_resnet18.pth"

    for epoch in range(NUM_EPOCHS):
        start_time = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = validate(model, valid_loader, criterion)
        elapsed = time.time() - start_time

        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] "
              f"Train Loss: {train_loss:.4f} Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Val Acc: {val_acc:.4f} | "
              f"耗时: {elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  → 保存新的最优模型 (Val Acc: {val_acc:.4f}) 到 {save_path}")

    print(f"\n训练完成,种子={SEED}, 最优验证集准确率: {best_val_acc:.4f}")