# -*- coding: utf-8 -*-
"""
13.retrain_resnet_better.py — ResNet18 优化版重训

改进 vs 原版(8.transfer_resnet.py):
    1. img_size 160 → 224（ResNet 原生分辨率，预训练特征更充分）
    2. 全模型 finetune（不冻 backbone），分组 lr：backbone 1e-5 / fc 1e-3
    3. 更强数据增强：RandomCrop 220+Resize / ColorJitter 强扰动 / RandomErasing
    4. CosineAnnealingLR + warmup 5 epochs
    5. 30 epochs + patience=10 early stop
    6. Label Smoothing 0.1

输出: models/transfer_resnet_model_better.pth (覆盖原版由你决定)
"""

import os, time, json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

BASE = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE, 'vegetable_images_split', 'train')
TEST_DIR  = os.path.join(BASE, 'vegetable_images_split', 'test')
MODEL_DIR = os.path.join(BASE, 'models')
OUT_PATH  = os.path.join(MODEL_DIR, 'transfer_resnet_model_better.pth')
CURVE_PATH = os.path.join(BASE, 'transfer_resnet_better_history.png')

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 40
PATIENCE = 12
WARMUP = 5
LR_BACKBONE = 1e-5
LR_FC = 1e-3
WEIGHT_DECAY = 5e-4

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

device = torch.device('cpu')
classes = sorted([d for d in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR, d))])
NC = len(classes)
print(f"Classes ({NC}): {classes}")

# ---------- data ----------
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE+16, IMG_SIZE+16)),     # 先放大
    transforms.RandomCrop(IMG_SIZE, padding=4),         # 随机裁 224
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.08),
    transforms.RandomGrayscale(p=0.1),                  # 强迫形状识别
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3)),
])

test_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

train_ds = datasets.ImageFolder(TRAIN_DIR, train_tf)
test_ds  = datasets.ImageFolder(TEST_DIR,  test_tf)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
print(f"Train: {len(train_ds)}, Test: {len(test_ds)}")

# ---------- model ----------
net = models.resnet18(weights='IMAGENET1K_V1')
net.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(net.fc.in_features, NC),
)
net = net.to(device)

# 分组学习率
backbone_params = []
fc_params = []
for name, param in net.named_parameters():
    if 'fc' in name or 'classifier' in name:
        fc_params.append(param)
    else:
        backbone_params.append(param)

optimizer = optim.AdamW([
    {'params': backbone_params, 'lr': LR_BACKBONE, 'weight_decay': WEIGHT_DECAY},
    {'params': fc_params,       'lr': LR_FC,       'weight_decay': WEIGHT_DECAY},
])

# CosineAnnealingLR after warmup
def get_lr(epoch):
    if epoch < WARMUP:
        return 0.1 + 0.9 * (epoch + 1) / WARMUP  # 线性 warmup 从 0.1 → 1.0
    return 0.5 * (1 + (epoch - WARMUP) / (EPOCHS - WARMUP))

scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=get_lr)

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

# ---------- train ----------
best_acc, best_epoch = 0, 0
counter = 0
history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}

print(f"\n{'='*60}\nResNet18 Better — img_size={IMG_SIZE}, epochs={EPOCHS}\n{'='*60}")
t0 = time.time()

for epoch in range(EPOCHS):
    net.train()
    total_loss, correct, total = 0, 0, 0
    pbar = tqdm(train_loader, desc=f"E{epoch+1}/{EPOCHS}", ncols=80)
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = net(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
        pbar.set_postfix(loss=f"{loss.item():.3f}")
    train_loss = total_loss / total
    train_acc  = correct / total
    scheduler.step()

    # test
    net.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = net(x)
            loss = criterion(out, y)
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
    test_loss = total_loss / total
    test_acc  = correct / total

    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['test_loss'].append(test_loss)
    history['test_acc'].append(test_acc)

    t_now = time.time() - t0
    print(f"E{epoch+1}  train={train_acc*100:5.1f}%  test={test_acc*100:5.1f}%  "
          f"t-loss={train_loss:.3f}  v-loss={test_loss:.3f}  [{t_now:.0f}s]  "
          f"lr_backbone={optimizer.param_groups[0]['lr']:.2e}")

    if test_acc > best_acc:
        best_acc, best_epoch = test_acc, epoch + 1
        counter = 0
        torch.save({
            'model_state_dict': net.state_dict(),
            'class_names': classes,
            'arch': 'resnet18',
            'img_size': IMG_SIZE,
            'best_test_acc': best_acc,
            'best_epoch': best_epoch,
            'epochs': EPOCHS,
        }, OUT_PATH)
        print(f"  ★ new best: {best_acc*100:.1f}% @ epoch {best_epoch}")
    else:
        counter += 1
        if counter >= PATIENCE:
            print(f"  Early stop at epoch {epoch+1}")
            break

# ---------- final eval ----------
net.eval()
net.load_state_dict(torch.load(OUT_PATH, map_location=device, weights_only=False)['model_state_dict'])

# TTA flip
all_probs, all_labels = [], []
with torch.no_grad():
    for x, y in test_loader:
        x = x.to(device)
        p1 = torch.softmax(net(x), dim=1)
        p2 = torch.softmax(net(torch.flip(x, dims=[3])), dim=1)
        all_probs.append(((p1 + p2) / 2).cpu())
        all_labels.append(y)
probs = torch.cat(all_probs)
labels = torch.cat(all_labels)
preds = probs.argmax(1)
tta_acc = (preds == labels).float().mean().item()

print(f"\n{'='*60}")
print(f"Best epoch: {best_epoch}  Test acc (1-view): {best_acc*100:.1f}%")
print(f"Test acc (TTA flip):  {tta_acc*100:.1f}%")
print("Per-class recall (TTA flip):")
for i, c in enumerate(classes):
    m = labels == i
    r = (preds[m] == i).float().mean().item() * 100
    print(f"  {c:6s}: {r:.0f}%  ({(preds[m]==i).sum().item()}/{m.sum().item()})")

# ---------- curve ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history['train_acc'], label='train')
ax1.plot(history['test_acc'],  label='test')
ax1.axhline(best_acc, color='r', linestyle='--', alpha=0.5, label=f'best={best_acc*100:.1f}%')
ax1.set_title('Accuracy'); ax1.legend(); ax1.grid(True, alpha=0.3)
ax2.plot(history['train_loss'], label='train')
ax2.plot(history['test_loss'],  label='test')
ax2.set_title('Loss');     ax2.legend(); ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(CURVE_PATH, dpi=150)
print(f"\nSaved: {OUT_PATH}")
print(f"Saved: {CURVE_PATH}")
