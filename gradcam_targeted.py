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

# 直接指定挑选好的差异样本(真实类别 + 完整文件路径 + baseline误判成了什么)
SAMPLES = [
    {
        "true_class": "Bacterial_spot",
        "baseline_wrong_as": "Early_blight",
        "path": r"E:\archive\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)\valid\Tomato___Bacterial_spot\01d7f4fe-793f-4a9b-bc8b-8aa05200984f___GCREC_Bact.Sp 2984.JPG"
    },
    {
        "true_class": "Bacterial_spot",
        "baseline_wrong_as": "Yellow_Leaf_Curl_Virus",
        "path": r"E:\archive\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)\valid\Tomato___Bacterial_spot\01d9fc8d-5083-468d-a583-885f33517cdd___GCREC_Bact.Sp 3422.JPG"
    },
    {
        "true_class": "Bacterial_spot",
        "baseline_wrong_as": "Late_blight",
        "path": r"E:\archive\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)\valid\Tomato___Bacterial_spot\111a63c7-6445-47a4-a0d6-9157fd82b804___UF.GRC_BS_Lab Leaf 0565.JPG"
    },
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

def preprocess_image(img_path, degrade_size=None):
    img = Image.open(img_path).convert('RGB')
    if degrade_size:
        img = img.resize((degrade_size, degrade_size))
    img = img.resize((IMG_SIZE, IMG_SIZE))
    rgb_img = np.array(img).astype(np.float32) / 255.0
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

    baseline_model = build_baseline_model(num_classes)
    baseline_model.load_state_dict(torch.load("best_baseline_resnet18.pth", map_location=device))
    baseline_model.eval()

    cl_model = ResNetWithFeatures(num_classes).to(device)
    cl_model.load_state_dict(torch.load("best_centerloss_resnet18.pth", map_location=device))
    cl_model.eval()

    baseline_target_layer = baseline_model.layer4[-1]
    cl_target_layer = cl_model.backbone.layer4[-1]

    n_samples = len(SAMPLES)
    fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4 * n_samples))

    for i, sample in enumerate(SAMPLES):
        # 只做112退化版本(因为这就是baseline出错的条件)
        input_degraded, rgb_degraded = preprocess_image(sample["path"], degrade_size=112)

        cam_base = generate_cam(baseline_model, baseline_target_layer, input_degraded, rgb_degraded)
        cam_cl = generate_cam(cl_model, cl_target_layer, input_degraded, rgb_degraded)

        axes[i, 0].imshow(rgb_degraded)
        axes[i, 0].set_title(f"True: {sample['true_class']}\n(112 Degraded, Original)", fontsize=10)
        axes[i, 1].imshow(cam_base)
        axes[i, 1].set_title(f"Baseline CAM\n(Misclassified as {sample['baseline_wrong_as']})", fontsize=10)
        axes[i, 2].imshow(cam_cl)
        axes[i, 2].set_title(f"CenterLoss CAM\n(Correctly Classified)", fontsize=10)

        for ax in axes[i]:
            ax.axis('off')

    plt.tight_layout()
    plt.savefig("gradcam_targeted_comparison.png", dpi=150, bbox_inches='tight')
    print("针对性Grad-CAM对比图已保存到: gradcam_targeted_comparison.png")