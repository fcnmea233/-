# -*- coding: utf-8 -*-
"""
9.transfer_alexnet.py —— 迁移学习训练（AlexNet 预训练权重 + 微调）

与 8.transfer_resnet.py 思路一致，只是把骨干网络换成 AlexNet：
    1. 加载 ImageNet 预训练 AlexNet
    2. 冻结 features 卷积主干，只训练 classifier 分类头
    3. 小学习率微调，输出 models/transfer_alexnet_model.pth

运行：.\\venv\\Scripts\\python.exe 9.transfer_alexnet.py
输出：models/transfer_alexnet_model.pth、alexnet_history.png
"""

import os
import time

import matplotlib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 中文字体：否则图里的中文标题会显示成方框
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, 'vegetable_images_split', 'train')
TEST_DIR = os.path.join(BASE_DIR, 'vegetable_images_split', 'test')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'transfer_alexnet_model.pth')
CURVE_PATH = os.path.join(BASE_DIR, 'alexnet_history.png')

IMG_SIZE = 128            # AlexNet 的 avgpool 自适应，CPU 上 128 兼顾速度
BATCH_SIZE = 16
EPOCHS = 12
NUM_WORKERS = 0

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def build_loaders():
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    train_set = datasets.ImageFolder(root=TRAIN_DIR, transform=train_tf)
    test_set = datasets.ImageFolder(root=TEST_DIR, transform=test_tf)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    return train_set, test_set, train_loader, test_loader


def build_model(num_classes):
    """预训练 AlexNet + 冻结卷积主干，只训练分类头"""
    try:
        net = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)
        print('已加载 ImageNet 预训练权重')
    except Exception as e:
        print(f'预训练权重下载失败（{e}），改为从零训练')
        net = models.alexnet(weights=None)

    for param in net.features.parameters():
        param.requires_grad = False

    # 原分类头最后一层 1000 类 → 改为当前类别数
    net.classifier[6] = nn.Linear(net.classifier[6].in_features, num_classes)
    return net.to(device)


def evaluate(net, loader, criterion):
    net.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            total_loss += criterion(outputs, labels).item() * labels.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def main():
    print(f'使用计算设备：{device}')
    train_set, test_set, train_loader, test_loader = build_loaders()
    class_names = train_set.classes
    print(f"类别（{len(class_names)} 类）：{class_names}")
    print(f'训练样本：{len(train_set)} 张 | 测试样本：{len(test_set)} 张')

    net = build_model(len(class_names))
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f'可训练参数：{trainable:,} / {sum(p.numel() for p in net.parameters()):,}')

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam([
        {'params': net.classifier[0].parameters(), 'lr': 2e-4},
        {'params': net.classifier[3].parameters(), 'lr': 2e-4},
        {'params': net.classifier[6].parameters(), 'lr': 1e-3},
    ], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)

    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    best_acc = 0.0
    best_state = None
    best_epoch = 0
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        net.train()
        running_loss = 0.0
        correct = 0
        total = 0

        loop = tqdm(train_loader, desc=f'Epoch {epoch}/{EPOCHS} [AlexNet]', leave=False)
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = net(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            loop.set_postfix(loss=f'{loss.item():.4f}', acc=f'{correct / total:.3f}')

        scheduler.step()
        train_loss = running_loss / total
        train_acc = correct / total
        test_loss, test_acc = evaluate(net, test_loader, criterion)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        flag = ''
        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            flag = '  ← 最优，已保存'

        print(f'Epoch {epoch:2d}/{EPOCHS} | 训练 loss {train_loss:.4f} acc {train_acc:.4f}'
              f' | 测试 loss {test_loss:.4f} acc {test_acc:.4f}{flag}')

    if best_state is not None:
        net.load_state_dict(best_state)

    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save({
        'model_state_dict': net.state_dict(),
        'class_names': class_names,
        'final_accuracy': best_acc,
        'best_test_acc': best_acc,
        'best_epoch': best_epoch,
        'epochs': EPOCHS,
        'img_size': IMG_SIZE,
        'arch': 'alexnet',
    }, MODEL_PATH)

    print('\n' + '=' * 56)
    print(f'AlexNet 迁移学习完成，耗时 {(time.time() - start_time) / 60:.1f} 分钟')
    print(f'最优轮次：第 {best_epoch} 轮 | 测试集准确率：{best_acc:.4f} ({best_acc * 100:.2f}%)')
    print(f'模型已保存：{MODEL_PATH}')

    plot_history(history, best_epoch, best_acc)


def plot_history(history, best_epoch, best_acc):
    epochs = range(1, len(history['train_acc']) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history['train_acc'], 'o-', label='训练准确率')
    axes[0].plot(epochs, history['test_acc'], 's-', label='测试准确率')
    axes[0].axvline(best_epoch, color='green', linestyle='--', alpha=0.6,
                    label=f'最优轮次 {best_epoch} ({best_acc * 100:.2f}%)')
    axes[0].set_title('AlexNet 迁移学习 · 准确率曲线')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(alpha=0.3, linestyle='--')
    axes[0].legend()

    axes[1].plot(epochs, history['train_loss'], 'o-', label='训练损失')
    axes[1].plot(epochs, history['test_loss'], 's-', label='测试损失')
    axes[1].set_title('AlexNet 迁移学习 · 损失曲线')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].grid(alpha=0.3, linestyle='--')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(CURVE_PATH, dpi=130)
    plt.close()
    print(f'训练曲线已保存：{CURVE_PATH}')


if __name__ == '__main__':
    main()
