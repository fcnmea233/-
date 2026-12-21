# -*- coding: utf-8 -*-
"""
③ CNN 模型训练与评估

运行方式：
    python 3.train_cnn.py

输入：./vegetable_images_split/{train,test}/<类别>/
输出：
    ./models/vegetable_classification_model.pth   教师模型（界面默认读取）
    ./training_history.png                    训练曲线
    ./prediction_<类别>.png                   单张预测可视化

要点：
    1. 训练集带数据增强，测试集只做 Resize + 标准化；
    2. 三级数据容错：强制 RGB → verify() 校验 → 过滤 None 样本；
    3. matplotlib 使用 Agg 后端，只保存图片不弹窗。
"""

import os

import matplotlib
matplotlib.use('Agg')                     # 不开窗口，只画图到文件
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from PIL import Image
from tqdm import tqdm

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

IMG_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 40
LEARNING_RATE = 0.001

DATA_DIR = './vegetable_images_split'
MODEL_DIR = './models'
MODEL_PATH = os.path.join(MODEL_DIR, 'vegetable_classification_model.pth')

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class VegetableCNN(nn.Module):
    """4 层卷积 + 2 层全连接的轻量 CNN，输入固定 128×128"""

    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        # 128×8×8 是硬编码的：修改输入尺寸（如 224）必须同步改为 128*14*14
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def custom_image_loader(path):
    """自定义加载器：强制 RGB，打不开返回 None 而不是抛异常"""
    try:
        with open(path, 'rb') as f:       # 按二进制流读取，兼容 Windows 中文路径
            img = Image.open(f)
            img = img.convert('RGB')      # 灰度图、RGBA 图统一转 3 通道
            return img
    except Exception as e:
        print(f"跳过损坏/无效图片：{path}（{e}）")
        return None


def is_valid_image(path):
    """检查文件头是否损坏，不解码像素，速度快"""
    try:
        with open(path, 'rb') as f:
            Image.open(f).verify()
        return True
    except Exception:
        return False


class FilteredDataset(Dataset):
    """已过滤掉无效样本的数据集，transform 在 __getitem__ 中应用"""

    def __init__(self, samples, targets, transform=None):
        self.samples = samples
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image = self.samples[idx]
        if self.transform is not None:
            image = self.transform(image)
        return image, self.targets[idx]


def build_dataset(root, transform):
    """构建 ImageFolder 并过滤掉 loader 返回 None 的脏样本"""
    raw_dataset = datasets.ImageFolder(root=root, loader=custom_image_loader)
    valid_samples, valid_targets = [], []
    for idx in range(len(raw_dataset)):
        sample, target = raw_dataset[idx]
        if sample is not None:
            valid_samples.append(sample)
            valid_targets.append(target)
    return FilteredDataset(valid_samples, valid_targets, transform=transform), raw_dataset.classes


def build_transforms():
    """训练集做增强，测试集只做确定性的 Resize + 标准化"""
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation(20),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_transform, val_transform


def train_one_epoch(model, loader, criterion, optimizer, device, epoch_desc):
    """训练一个 epoch，返回按样本数加权的平均损失与准确率"""
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0

    pbar = tqdm(loader, desc=epoch_desc, leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()      # 1. 清空上批梯度
        loss.backward()            # 2. 反向传播求梯度
        optimizer.step()           # 3. 更新参数

        train_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        train_correct += (predicted == labels).sum().item()
        train_total += labels.size(0)

        pbar.set_postfix(loss=f"{train_loss / train_total:.3f}",
                         acc=f"{train_correct / train_total:.3f}")

    return train_loss / train_total, train_correct / train_total


def evaluate(model, loader, criterion, device, desc='Test'):
    """验证 / 测试，返回平均损失与准确率"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():              # 不构建计算图，省显存
        pbar = tqdm(loader, desc=desc, leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def plot_history(history, save_path='training_history.png'):
    """保存准确率 + 损失曲线；绘图失败则回退为打印文本表格"""
    try:
        epochs = range(1, len(history['train_acc']) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        axes[0].plot(epochs, history['train_acc'], 'o-', label='训练准确率')
        axes[0].plot(epochs, history['test_acc'], 's-', label='测试准确率')
        axes[0].set_title('准确率曲线')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(epochs, history['train_loss'], 'o-', label='训练损失')
        axes[1].plot(epochs, history['test_loss'], 's-', label='测试损失')
        axes[1].set_title('损失曲线')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"训练曲线已保存：{save_path}")
    except Exception as e:
        print(f"绘图失败（{e}），改为输出文本表格：")
        print("Epoch\tTrainLoss\tTrainAcc\tTestLoss\tTestAcc")
        for i in range(len(history['train_acc'])):
            print(f"{i + 1}\t{history['train_loss'][i]:.4f}\t\t{history['train_acc'][i]:.4f}\t\t"
                  f"{history['test_loss'][i]:.4f}\t\t{history['test_acc'][i]:.4f}")


def predict_single_image(model, device, image_path, class_names, save_path=None):
    """对单张图片预测，并保存带标题的可视化结果"""
    _, val_transform = build_transforms()
    image = Image.open(image_path).convert('RGB')            # 统一转 RGB
    img_tensor = val_transform(image).unsqueeze(0).to(device)  # 增加 batch 维度

    with torch.no_grad():
        outputs = model(img_tensor)
        prob = torch.softmax(outputs, dim=1)                 # logits → 概率
        confidence, pred_idx = torch.max(prob, 1)

    pred_class = class_names[pred_idx.item()]
    confidence = confidence.item() * 100
    print(f"示例图片预测结果：{pred_class}（置信度 {confidence:.2f}%）")

    if save_path is None:
        save_path = f"prediction_{pred_class}.png"
    try:
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.imshow(image)
        ax.axis('off')
        ax.set_title(f"预测结果：{pred_class}\n置信度：{confidence:.2f}%", fontsize=14)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"预测可视化已保存：{save_path}")
    except Exception as e:
        print(f"预测可视化保存失败（{e}）")

    return pred_class, confidence


def find_sample_image():
    """优先使用文档约定的示例图，不存在则取该类别下任意一张"""
    preferred = os.path.join(DATA_DIR, 'test', '番茄', '番茄_1.jpg')
    if os.path.exists(preferred):
        return preferred
    class_dir = os.path.join(DATA_DIR, 'test', '番茄')
    if os.path.isdir(class_dir):
        for name in sorted(os.listdir(class_dir)):
            if os.path.splitext(name)[1].lower() in {'.jpg', '.jpeg', '.png', '.bmp'}:
                return os.path.join(class_dir, name)
    return None


def main():
    if not os.path.isdir(DATA_DIR):
        print(f"未找到划分后的数据集目录：{DATA_DIR}")
        print("请先运行 python 2.split_data.py 完成训练/测试集划分")
        return

    train_dir = os.path.join(DATA_DIR, 'train')
    test_dir = os.path.join(DATA_DIR, 'test')
    if not os.path.isdir(train_dir) or not os.path.isdir(test_dir):
        print("数据集目录不完整，应包含 train/ 与 test/ 两个子目录")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用计算设备：{device}")

    os.makedirs(MODEL_DIR, exist_ok=True)

    train_transform, val_transform = build_transforms()
    print("正在加载训练集...")
    train_dataset, class_names = build_dataset(train_dir, train_transform)
    print("正在加载测试集...")
    test_dataset, test_classes = build_dataset(test_dir, val_transform)

    if class_names != test_classes:
        print(f"训练集与测试集类别不一致：{class_names} vs {test_classes}")
        return

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"类别（{len(class_names)} 类）：{class_names}")
    print(f"训练样本：{len(train_dataset)} 张 | 测试样本：{len(test_dataset)} 张")

    model = VegetableCNN(num_classes=len(class_names)).to(device)
    print("模型结构：")
    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # 后期逐步降学习率，让 8 分类的收敛更充分、末尾抖动更小
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.3)

    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}

    print("开始训练模型...")
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            f"Epoch {epoch + 1}/{EPOCHS} [Train]")
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device,
            f"Epoch {epoch + 1}/{EPOCHS} [Test]")

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        scheduler.step()

        print(f"Epoch {epoch + 1} 总结：")
        print(f"训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.4f}")
        print(f"测试损失: {test_loss:.4f} | 测试准确率: {test_acc:.4f}")

    plot_history(history)

    final_loss, final_acc = evaluate(model, test_loader, criterion, device, 'Final Test')
    correct = round(final_acc * len(test_dataset))
    print(f"测试集最终准确率：{final_acc:.4f} ({correct}/{len(test_dataset)})")

    sample_path = find_sample_image()
    if sample_path:
        predict_single_image(model, device, sample_path, class_names)
    else:
        print("未找到示例图片，跳过单张预测演示")

    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'class_names': class_names,        # 类别名必须随模型一起保存
        'final_accuracy': final_acc,
        'epochs': EPOCHS,
        'history': history,
    }, MODEL_PATH)
    print(f"模型已保存为：{os.path.abspath(MODEL_PATH)}")


if __name__ == '__main__':
    main()
