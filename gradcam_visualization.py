import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torch.nn as nn
import timm
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
FEAT_DIM = 512

# Set PLANT_DATA_ROOT to your local dataset folder, or edit the fallback below.
DATA_ROOT = os.environ.get(
    "PLANT_DATA_ROOT",
    r"E:\archive\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)",
)
VALID_DIR = os.path.join(DATA_ROOT, "valid")

# ===== 挑选要可视化的图片:重点挑番茄容易混淆的病害类别 =====
# 格式: (类别文件夹名, 具体图片文件名)
# 先用类别文件夹里的任意一张图,后面可以替换成具体的错分案例
SAMPLE_CLASSES = [
    "Tomato___Bacterial_spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Tomato_mosaic_virus",
]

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

def get_first_image_path(class_name):
    """拿到该类别文件夹下第一张图片的路径"""
    class_dir = os.path.join(VALID_DIR, class_name)
    files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    return os.path.join(class_dir, files[0])

def preprocess_image(img_path, degrade_size=None):
    """
    加载图片,可选先做退化处理
    返回: (归一化后的tensor用于模型输入, 0-1范围的numpy数组用于CAM叠加显示)
    """
    img = Image.open(img_path).convert('RGB')

    if degrade_size:
        img = img.resize((degrade_size, degrade_size))

    img = img.resize((IMG_SIZE, IMG_SIZE))

    rgb_img = np.array(img).astype(np.float32) / 255.0  # 用于显示的0-1数组

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])
    input_tensor = transform(img).unsqueeze(0).to(device)

    return input_tensor, rgb_img

def generate_cam(model, target_layer, input_tensor, rgb_img):
    cam = GradCAM(model=model, target_layers=[target_layer])
    grayscale_cam = cam(input_tensor=input_tensor)[0]
    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
    return visualization

if __name__ == "__main__":
    num_classes = 38

    # 加载两个模型
    baseline_model = build_baseline_model(num_classes)
    baseline_model.load_state_dict(torch.load("best_baseline_resnet18.pth", map_location=device))
    baseline_model.eval()

    cl_model = ResNetWithFeatures(num_classes).to(device)
    cl_model.load_state_dict(torch.load("best_centerloss_resnet18.pth", map_location=device))
    cl_model.eval()

    # 两个模型的目标层(ResNet18最后一个卷积block)
    baseline_target_layer = baseline_model.layer4[-1]
    cl_target_layer = cl_model.backbone.layer4[-1]

    n_samples = len(SAMPLE_CLASSES)
    fig, axes = plt.subplots(n_samples, 5, figsize=(20, 4 * n_samples))

    for i, class_name in enumerate(SAMPLE_CLASSES):
        img_path = get_first_image_path(class_name)

        # ===== 清晰图像 =====
        input_clean, rgb_clean = preprocess_image(img_path, degrade_size=None)
        cam_clean_base = generate_cam(baseline_model, baseline_target_layer, input_clean, rgb_clean)
        cam_clean_cl = generate_cam(cl_model, cl_target_layer, input_clean, rgb_clean)

        # ===== 112退化图像 =====
        input_degraded, rgb_degraded = preprocess_image(img_path, degrade_size=112)
        cam_degraded_base = generate_cam(baseline_model, baseline_target_layer, input_degraded, rgb_degraded)
        cam_degraded_cl = generate_cam(cl_model, cl_target_layer, input_degraded, rgb_degraded)

        short_name = class_name.replace("Tomato___", "")

        axes[i, 0].imshow(rgb_clean)
        axes[i, 0].set_title(f"{short_name}\n(Original)", fontsize=10)
        axes[i, 1].imshow(cam_clean_base)
        axes[i, 1].set_title("Baseline CAM\n(Clean)", fontsize=10)
        axes[i, 2].imshow(cam_clean_cl)
        axes[i, 2].set_title("CenterLoss CAM\n(Clean)", fontsize=10)
        axes[i, 3].imshow(cam_degraded_base)
        axes[i, 3].set_title("Baseline CAM\n(112 Degraded)", fontsize=10)
        axes[i, 4].imshow(cam_degraded_cl)
        axes[i, 4].set_title("CenterLoss CAM\n(112 Degraded)", fontsize=10)

        for ax in axes[i]:
            ax.axis('off')

    plt.tight_layout()
    plt.savefig("gradcam_comparison.png", dpi=150, bbox_inches='tight')
    print("Grad-CAM对比图已保存到: gradcam_comparison.png")