import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import timm

model = timm.create_model('resnet18', pretrained=False, num_classes=38)
print(model.get_classifier())  # 看分类头的输入维度
print(f"特征维度: {model.num_features}")