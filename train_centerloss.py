import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import sys
import torch
import torch.nn as nn
import torch.optim as optim
import timm
import time
from dataset import get_dataloaders
from center_loss import CenterLoss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

NUM_EPOCHS = 20
LEARNING_RATE = 0.0001
CENTER_LOSS_LR = 0.5
CENTER_LOSS_WEIGHT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.003
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42
FEAT_DIM = 512

print(f"当前Center Loss权重: {CENTER_LOSS_WEIGHT}, 随机种子: {SEED}")

torch.manual_seed(SEED)

class ResNetWithFeatures(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = timm.create_model('resnet18', pretrained=True, num_classes=0)
        self.classifier = nn.Linear(FEAT_DIM, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits, features

def train_one_epoch(model, loader, ce_criterion, center_criterion, optimizer, center_optimizer):
    model.train()
    running_loss = 0.0
    running_ce_loss = 0.0
    running_center_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        center_optimizer.zero_grad()

        logits, features = model(images)
        ce_loss = ce_criterion(logits, labels)
        center_loss = center_criterion(features, labels)
        loss = ce_loss + CENTER_LOSS_WEIGHT * center_loss

        loss.backward()
        optimizer.step()
        center_optimizer.step()

        running_loss += loss.item() * images.size(0)
        running_ce_loss += ce_loss.item() * images.size(0)
        running_center_loss += center_loss.item() * images.size(0)
        _, predicted = logits.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return (running_loss / total, running_ce_loss / total,
            running_center_loss / total, correct / total)

def validate(model, loader, ce_criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits, _ = model(images)
            loss = ce_criterion(logits, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = logits.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total

if __name__ == "__main__":
    train_loader, valid_loader, class_names = get_dataloaders()
    num_classes = len(class_names)

    model = ResNetWithFeatures(num_classes).to(device)
    ce_criterion = nn.CrossEntropyLoss()
    center_criterion = CenterLoss(num_classes, FEAT_DIM, device)

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    center_optimizer = optim.SGD(center_criterion.parameters(), lr=CENTER_LOSS_LR)

    best_val_acc = 0.0
    save_path = f"best_centerloss_w{CENTER_LOSS_WEIGHT}_seed{SEED}_resnet18.pth"

    for epoch in range(NUM_EPOCHS):
        start_time = time.time()

        total_loss, ce_loss, c_loss, train_acc = train_one_epoch(
            model, train_loader, ce_criterion, center_criterion, optimizer, center_optimizer
        )
        val_loss, val_acc = validate(model, valid_loader, ce_criterion)

        elapsed = time.time() - start_time

        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] "
              f"Train Loss: {total_loss:.4f} (CE: {ce_loss:.4f}, Center: {c_loss:.4f}) "
              f"Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Val Acc: {val_acc:.4f} | "
              f"耗时: {elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  → 保存新的最优模型 (Val Acc: {val_acc:.4f}) 到 {save_path}")

    print(f"\n训练完成,权重={CENTER_LOSS_WEIGHT}, 种子={SEED}, 最优验证集准确率: {best_val_acc:.4f}")