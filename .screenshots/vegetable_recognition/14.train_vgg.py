# -*- coding: utf-8 -*-
"""
⑭ 自建 VGG 风格网络（VGGNet-Mini）训练 —— 第 5 个模型

运行方式：
    python 14.train_vgg.py

与 3.train_cnn.py 的 VegetableCNN 的区别：
    - 4 个 VGG 块，每块 2 层 3x3 卷积 + BatchNorm + ReLU + MaxPool，网络更深；
    - 用 AdaptiveAvgPool2d(2) 替代硬编码的全连接维度，输入尺寸改动更灵活；
    - AdamW + 余弦退火 + Label Smoothing + 更强的数据增强。

输出：
    ./models/vgg_model.pth                     模型权重（含类别、准确率、训练历史）
    ./web/static/img/vgg_history.png           训练曲线（供前端「训练曲线」页展示）
"""

import copy
import os

# 避免 Windows 下 matplotlib 与 PyTorch 重复加载 OpenMP 运行时导致进程异常退出
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from PIL import Image
from tqdm import tqdm

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

DATA_DIR = './vegetable_images_split'
MODEL_DIR = './models'
MODEL_PATH = os.path.join(MODEL_DIR, 'vgg_model.pth')
HISTORY_PNG = './web/static/img/vgg_history.png'

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class VGGMini(nn.Module):
    """4 个 VGG 块（每块 2 层 3x3 卷积 + BN + ReLU + MaxPool），输入 128×128"""

    def __init__(self, num_classes=8):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 128x128 -> 64x64
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.10),
            # Block 2: 64x64 -> 32x32
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.15),
            # Block 3: 32x32 -> 16x16
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.20),
            # Block 4: 16x16 -> 8x8
            nn.Conv2d(128, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(2)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256 * 2 * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def custom_image_loader(path):
    try:
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')
    except Exception as e:
        print(f'跳过损坏/无效图片：{path}（{e}）')
        return None


def is_valid_image(path):
    try:
        with open(path, 'rb') as f:
            Image.open(f).verify()
        return True
    except Exception:
        return False


class FilteredDataset(Dataset):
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
    raw_dataset = datasets.ImageFolder(root=root, loader=custom_image_loader)
    valid_samples, valid_targets = [], []
    skipped = 0
    for idx in range(len(raw_dataset)):
        sample, target = raw_dataset[idx]
        if sample is not None:
            valid_samples.append(sample)
            valid_targets.append(target)
        else:
            skipped += 1
    if skipped:
        print(f'已过滤无效图片 {skipped} 张')
    return FilteredDataset(valid_samples, valid_targets, transform=transform), raw_dataset.classes


def build_transforms():
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_transform, val_transform


def train_one_epoch(model, loader, criterion, optimizer, device, desc):
    model.train()
    total_loss = correct = total = 0
    pbar = tqdm(loader, desc=desc, leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
        pbar.set_postfix(loss=f'{total_loss / total:.3f}', acc=f'{correct / total:.3f}')
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device, desc='Test'):
    model.eval()
    total_loss = correct = total = 0
    with torch.no_grad():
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


def plot_history(history, best_epoch, save_path):
    try:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        epochs = range(1, len(history['train_acc']) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        axes[0].plot(epochs, history['train_acc'], 'o-', markersize=3, label='训练准确率')
        axes[0].plot(epochs, history['test_acc'], 's-', markersize=3, label='测试准确率')
        axes[0].axvline(best_epoch, color='green', linestyle='--', alpha=0.6,
                        label=f'最优轮次 epoch {best_epoch}')
        axes[0].set_title('准确率曲线（VGGNet-Mini）')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(epochs, history['train_loss'], 'o-', markersize=3, label='训练损失')
        axes[1].plot(epochs, history['test_loss'], 's-', markersize=3, label='测试损失')
        axes[1].axvline(best_epoch, color='green', linestyle='--', alpha=0.6)
        axes[1].set_title('损失曲线（VGGNet-Mini）')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'训练曲线已保存：{save_path}')
    except Exception as e:
        print(f'绘图失败：{e}')


def main():
    if not os.path.isdir(DATA_DIR):
        print(f'未找到划分后的数据集目录：{DATA_DIR}')
        print('请先运行 python 2.split_data.py 完成训练/测试集划分')
        return

    train_dir = os.path.join(DATA_DIR, 'train')
    test_dir = os.path.join(DATA_DIR, 'test')
    if not os.path.isdir(train_dir) or not os.path.isdir(test_dir):
        print('数据集目录不完整，应包含 train/ 与 test/ 两个子目录')
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用计算设备：{device}')
    os.makedirs(MODEL_DIR, exist_ok=True)

    train_transform, val_transform = build_transforms()
    print('正在加载训练集...')
    train_dataset, class_names = build_dataset(train_dir, train_transform)
    print('正在加载测试集...')
    test_dataset, test_classes = build_dataset(test_dir, val_transform)
    if class_names != test_classes:
        print(f'训练集与测试集类别不一致：{class_names} vs {test_classes}')
        return

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    print(f'类别（{len(class_names)} 类）：{class_names}')
    print(f'训练样本：{len(train_dataset)} 张 | 测试样本：{len(test_dataset)} 张')

    model = VGGMini(num_classes=len(class_names)).to(device)
    print('模型结构：')
    print(model)
    print('参数量：%.2f M' % (sum(p.numel() for p in model.parameters()) / 1e6))

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    best_acc = 0.0
    best_epoch = 0
    best_state = None

    print('开始训练 VGGNet-Mini ...')
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            f'Epoch {epoch + 1}/{EPOCHS} [Train]')
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device,
            f'Epoch {epoch + 1}/{EPOCHS} [Test]')
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        mark = ''
        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            mark = '  ★ 最优'
            # 每次刷新最优就落盘，避免后续步骤异常导致训练白跑
            torch.save({
                'model_state_dict': best_state,
                'class_names': class_names,
                'arch': 'vggmini',
                'img_size': IMG_SIZE,
                'epochs': EPOCHS,
                'best_epoch': best_epoch,
                'best_test_acc': best_acc,
                'history': history,
            }, MODEL_PATH)
        print(f'Epoch {epoch + 1:02d} | 训练损失 {train_loss:.4f} | 训练准确率 {train_acc:.4f} '
              f'| 测试损失 {test_loss:.4f} | 测试准确率 {test_acc:.4f}{mark}')

    plot_history(history, best_epoch, HISTORY_PNG)

    if best_state is not None:
        model.load_state_dict(best_state)
    final_loss, final_acc = evaluate(model, test_loader, criterion, device, 'Final Test')
    correct = round(final_acc * len(test_dataset))
    print(f'最优轮次：epoch {best_epoch} | 测试集最终准确率：{final_acc:.4f} ({correct}/{len(test_dataset)})')

    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
        'arch': 'vggmini',
        'img_size': IMG_SIZE,
        'epochs': EPOCHS,
        'best_epoch': best_epoch,
        'best_test_acc': best_acc,
        'final_accuracy': final_acc,
        'history': history,
    }, MODEL_PATH)
    print(f'模型已保存为：{os.path.abspath(MODEL_PATH)}')


if __name__ == '__main__':
    main()
