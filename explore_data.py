import os
from collections import OrderedDict
import matplotlib.pyplot as plt
from PIL import Image

# ===== 配置区：根据你的实际路径修改 =====
# Set PLANT_DATA_ROOT to your local dataset folder, or edit the fallback below.
DATA_ROOT = os.environ.get(
    "PLANT_DATA_ROOT",
    r"E:\archive\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)",
)
TRAIN_DIR = os.path.join(DATA_ROOT, "train")
VALID_DIR = os.path.join(DATA_ROOT, "valid")

def count_images_per_class(data_dir):
    """统计每个类别文件夹里的图片数量"""
    class_counts = OrderedDict()
    for class_name in sorted(os.listdir(data_dir)):
        class_path = os.path.join(data_dir, class_name)
        if os.path.isdir(class_path):
            num_images = len([
                f for f in os.listdir(class_path)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ])
            class_counts[class_name] = num_images
    return class_counts

def check_corrupted_images(data_dir, class_counts):
    """检查是否有损坏的图片"""
    corrupted = []
    for class_name in class_counts.keys():
        class_path = os.path.join(data_dir, class_name)
        for fname in os.listdir(class_path):
            fpath = os.path.join(class_path, fname)
            try:
                img = Image.open(fpath)
                img.verify()
            except Exception as e:
                corrupted.append(fpath)
    return corrupted

def plot_class_distribution(class_counts, title, save_path):
    """画出类别分布柱状图"""
    plt.figure(figsize=(14, 8))
    plt.barh(list(class_counts.keys()), list(class_counts.values()))
    plt.xlabel("Number of Images")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"图已保存到: {save_path}")

if __name__ == "__main__":
    print("===== 统计训练集 =====")
    train_counts = count_images_per_class(TRAIN_DIR)
    for cls, cnt in train_counts.items():
        print(f"{cls}: {cnt}张")

    total_train = sum(train_counts.values())
    print(f"\n训练集总图片数: {total_train}")
    print(f"类别数: {len(train_counts)}")
    print(f"最多类别: {max(train_counts, key=train_counts.get)} ({max(train_counts.values())}张)")
    print(f"最少类别: {min(train_counts, key=train_counts.get)} ({min(train_counts.values())}张)")

    imbalance_ratio = max(train_counts.values()) / min(train_counts.values())
    print(f"最大/最小类别样本比例: {imbalance_ratio:.2f}")

    print("\n===== 统计验证集 =====")
    valid_counts = count_images_per_class(VALID_DIR)
    total_valid = sum(valid_counts.values())
    print(f"验证集总图片数: {total_valid}")

    print("\n===== 检查损坏图片（训练集，可能需要几分钟）=====")
    corrupted = check_corrupted_images(TRAIN_DIR, train_counts)
    if corrupted:
        print(f"发现{len(corrupted)}张损坏图片：")
        for c in corrupted[:10]:
            print(c)
    else:
        print("未发现损坏图片")

    plot_class_distribution(train_counts, "Training Set Class Distribution", "train_distribution.png")