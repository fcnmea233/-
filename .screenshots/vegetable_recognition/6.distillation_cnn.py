# -*- coding: utf-8 -*-
"""
⑥ 知识蒸馏训练（教师 → 学生）

运行方式：
    python 6.distillation_cnn.py

前置条件：
    models/vegetable_classification_model.pth   （教师模型，由 3.train_cnn.py 产出）
    vegetable_images_split/{train,test}/        （由 2.split_data.py 产出）

输出：
    models/distilled_vegetable_model.pth        （学生模型，只保存测试准确率最高的那一轮）

损失公式：
    Loss = α · T² · KL( softmax(student/T) ‖ softmax(teacher/T) ) + 1.0 · CrossEntropy(student, label)
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from PIL import Image
from tqdm import tqdm

IMG_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 0.001
TEMPERATURE = 2        # 温度 T，经验范围 2~20
ALPHA = 2.0            # 软损失权重（实验性取值，标准写法应取 0~1）

DATA_DIR = './vegetable_images_split'
MODEL_DIR = './models'
TEACHER_MODEL_PATH = os.path.join(MODEL_DIR, 'vegetable_classification_model.pth')
STUDENT_MODEL_PATH = os.path.join(MODEL_DIR, 'distilled_vegetable_model.pth')

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class VegetableCNN(nn.Module):
    """教师与学生结构完全相同（自我蒸馏实验）"""

    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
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


class DistillationLoss(nn.Module):
    """软标签（KL 散度）+ 硬标签（交叉熵）的蒸馏损失"""

    def __init__(self, temperature=10, alpha=0.7):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.kl_div = nn.KLDivLoss(reduction="batchmean")
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, student_logits, teacher_logits, labels):
        # 软标签：两边都除以温度 T
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)

        # 乘 T² 补偿温度带来的梯度尺度差异
        soft_loss = self.kl_div(student_soft, teacher_soft) * (self.temperature ** 2)
        hard_loss = self.ce_loss(student_logits, labels)

        total_loss = self.alpha * soft_loss + 1.0 * hard_loss
        return total_loss, soft_loss, hard_loss


def custom_image_loader(path):
    try:
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')
    except Exception:
        return None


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
    samples, targets = [], []
    for idx in range(len(raw_dataset)):
        sample, target = raw_dataset[idx]
        if sample is not None:
            samples.append(sample)
            targets.append(target)
    return FilteredDataset(samples, targets, transform=transform), raw_dataset.classes


def build_transforms():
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


def load_teacher_model(path, device):
    """加载教师模型并冻结全部参数"""
    if not os.path.exists(path):
        return None, None, None
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    class_names = checkpoint.get('class_names', ["土豆", "手机", "番茄", "胡萝卜",
                                                 "茄子", "西兰花", "青椒", "黄瓜"])
    teacher_model = VegetableCNN(num_classes=len(class_names)).to(device)
    teacher_model.load_state_dict(checkpoint['model_state_dict'])
    teacher_model.eval()
    for param in teacher_model.parameters():
        param.requires_grad = False          # 冻结，教师参数不参与更新
    return teacher_model, class_names, len(class_names)


def evaluate(model, loader, device):
    """返回 (平均损失, 准确率)"""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def main():
    if not os.path.isdir(DATA_DIR):
        print(f"未找到数据集目录：{DATA_DIR}，请先运行 python 2.split_data.py")
        return
    if not os.path.exists(TEACHER_MODEL_PATH):
        print(f"未找到教师模型：{TEACHER_MODEL_PATH}")
        print("请先运行 python 3.train_cnn.py 训练教师模型")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用计算设备：{device}")

    os.makedirs(MODEL_DIR, exist_ok=True)

    train_transform, val_transform = build_transforms()
    print("正在加载训练集...")
    train_dataset, class_names = build_dataset(os.path.join(DATA_DIR, 'train'), train_transform)
    print("正在加载测试集...")
    test_dataset, _ = build_dataset(os.path.join(DATA_DIR, 'test'), val_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"类别（{len(class_names)} 类）：{class_names}")
    print(f"训练样本：{len(train_dataset)} 张 | 测试样本：{len(test_dataset)} 张")

    # ---------- 加载教师并评估基准准确率 ----------
    teacher_model, teacher_classes, teacher_num = load_teacher_model(TEACHER_MODEL_PATH, device)
    if teacher_model is None:
        print("教师模型加载失败")
        return
    if teacher_classes != class_names:
        print(f"教师模型类别顺序 {teacher_classes} 与数据集 {class_names} 不一致，请检查数据")
        return

    _, teacher_acc = evaluate(teacher_model, test_loader, device)
    print(f"教师模型在测试集上的准确率：{teacher_acc:.4f} ({teacher_acc * 100:.2f}%)")

    # ---------- 初始化学生 ----------
    student_model = VegetableCNN(num_classes=teacher_num).to(device)
    distill_loss_fn = DistillationLoss(temperature=TEMPERATURE, alpha=ALPHA)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, student_model.parameters()),
                           lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.8)   # 每 5 轮学习率 ×0.8

    best_test_acc = 0.0
    best_epoch = 0

    print("开始蒸馏训练...")
    for epoch in range(EPOCHS):
        student_model.train()
        total_loss = 0.0
        total_samples = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Distill]", leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            with torch.no_grad():
                teacher_logits = teacher_model(images)     # 教师前向：不建计算图

            student_logits = student_model(images)         # 学生前向：需要梯度

            loss, soft_loss, hard_loss = distill_loss_fn(student_logits, teacher_logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            total_samples += labels.size(0)
            pbar.set_postfix(loss=f"{total_loss / total_samples:.4f}")

        scheduler.step()

        _, test_acc = evaluate(student_model, test_loader, device)
        avg_loss = total_loss / total_samples

        print(f"Epoch {epoch + 1} 总结：")
        print(f"平均训练损失：{avg_loss:.4f}")
        print(f"学生模型测试准确率：{test_acc:.4f} ({test_acc * 100:.2f}%)")
        print(f"教师模型基准准确率：{teacher_acc:.4f} ({teacher_acc * 100:.2f}%)")

        # 只在测试准确率提升时保存
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_epoch = epoch + 1
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": student_model.state_dict(),
                "best_test_acc": best_test_acc,
                "class_names": class_names,
                "temperature": TEMPERATURE,
                "alpha": ALPHA,
                "teacher_acc": teacher_acc,
            }, STUDENT_MODEL_PATH)
            print(f"最优模型已保存（测试准确率：{best_test_acc:.4f}）")

    print("\n========== 蒸馏训练完成 ==========")
    print(f"最优轮次：第 {best_epoch} 轮 | 学生测试准确率：{best_test_acc:.4f} ({best_test_acc * 100:.2f}%)")
    print(f"教师基准准确率：{teacher_acc:.4f} ({teacher_acc * 100:.2f}%)")
    print(f"提升：{(best_test_acc - teacher_acc) * 100:+.2f} 个百分点")
    print(f"蒸馏模型保存路径：{os.path.abspath(STUDENT_MODEL_PATH)}")


if __name__ == '__main__':
    main()
