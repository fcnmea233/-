# -*- coding: utf-8 -*-
"""Benchmark all 4 models + ensemble accuracy."""
import os, sys, time, json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
os.chdir(BASE)

from web.app import (load_single_model, load_transfer_model,
                      VegetableCNN, DEFAULT_CLASS_NAMES,
                      IMAGENET_MEAN, IMAGENET_STD, DEVICE)

MODEL_DIR = os.path.join(BASE, 'models')
TEST_DIR = os.path.join(BASE, 'vegetable_images_split', 'test')

classes = DEFAULT_CLASS_NAMES
NUM_CLASSES = len(classes)
print(f"Test dir: {TEST_DIR}")
print(f"Classes: {classes}")

# ----- load models -----
print("\n[1/4] Loading VegetableCNN (teacher)...")
teacher, t_cls, t_meta = load_single_model(os.path.join(MODEL_DIR, 'vegetable_classification_model.pth'))
print(f"  OK, meta={t_meta}")

print("[2/4] Loading Distilled CNN...")
student, s_cls, s_meta = load_single_model(os.path.join(MODEL_DIR, 'distilled_vegetable_model.pth'))
print(f"  OK, meta={s_meta}")

print("[3/4] Loading ResNet18 transfer...")
resnet, r_cls, r_meta, r_tf = load_transfer_model(os.path.join(MODEL_DIR, 'transfer_resnet_model.pth'))
print(f"  OK, meta={r_meta}")

print("[4/4] Loading AlexNet transfer...")
alex, a_cls, a_meta, a_tf = load_transfer_model(os.path.join(MODEL_DIR, 'transfer_alexnet_model.pth'))
print(f"  OK, meta={a_meta}")

print("=" * 70)

# ----- test each model -----
def eval_model(name, model, transform):
    ds = datasets.ImageFolder(TEST_DIR, transform)
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    total = len(ds)
    all_logits, all_labels = [], []
    t0 = time.time()
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(DEVICE))
            all_logits.append(out.cpu())
            all_labels.append(y)
    t1 = time.time()
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    preds = logits.argmax(dim=1)
    acc = (preds == labels).float().mean().item()
    per_class = []
    for i in range(NUM_CLASSES):
        mask = labels == i
        if mask.sum().item() == 0:
            per_class.append('-')
        else:
            r = (preds[mask] == i).float().mean().item() * 100
            per_class.append(f"{classes[i]}:{r:.0f}%")
    print(f"\n{name:20s} Acc={acc*100:5.1f}% ({int(acc*total)}/{total})  Time={t1-t0:.2f}s")
    print(f"  Per-class:  " + "  ".join(per_class))
    return logits, labels, acc

results = {}
results['VegetableCNN'] = eval_model('VegetableCNN', teacher, teacher_transform) \
    if False else None  # need to construct transform

# Construct transforms for CNN models (img_size=128)
cnn_tf = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

results['VegetableCNN'] = eval_model('VegetableCNN', teacher, cnn_tf)
results['Distilled']    = eval_model('Distilled',    student, cnn_tf)
results['ResNet18']     = eval_model('ResNet18',     resnet,  r_tf)
results['AlexNet']      = eval_model('AlexNet',      alex,    a_tf)

# ----- ensemble -----
print("\n" + "=" * 70)
print("Ensemble strategies")

# all logits use same labels (from ResNet18 loader which shares the same folder)
labels_all = results['ResNet18'][1]
total = labels_all.shape[0]

# 1) avg softmax
avg = torch.zeros(total, NUM_CLASSES)
for key in ['VegetableCNN', 'Distilled', 'ResNet18', 'AlexNet']:
    avg += torch.softmax(results[key][0], dim=1)
avg /= 4
avg_preds = avg.argmax(1)
avg_acc = (avg_preds == labels_all).float().mean().item()
print(f"Ensemble(avg softmax) Acc={avg_acc*100:.1f}%")

# 2) weighted avg (ResNet18 x3, others x1 — ResNet18 is usually best)
w_sum = torch.zeros(total, NUM_CLASSES)
weights = {'VegetableCNN': 1, 'Distilled': 1, 'ResNet18': 3, 'AlexNet': 1}
wt = sum(weights.values())
for key, w in weights.items():
    w_sum += w * torch.softmax(results[key][0], dim=1) / wt
w_preds = w_sum.argmax(1)
w_acc = (w_preds == labels_all).float().mean().item()
print(f"Ensemble(weighted)     Acc={w_acc*100:.1f}%  weights={weights}")

# 3) vote argmax (hard voting)
vote = torch.zeros(total, NUM_CLASSES)
for key in ['VegetableCNN', 'Distilled', 'ResNet18', 'AlexNet']:
    vote[torch.arange(total), results[key][0].argmax(1)] += 1
v_preds = vote.argmax(1)
v_acc = (v_preds == labels_all).float().mean().item()
print(f"Ensemble(hard vote)    Acc={v_acc*100:.1f}%")

# Per-class for best ensemble
best_acc = max(avg_acc, w_acc, v_acc)
best_preds = avg_preds if best_acc == avg_acc else (w_preds if best_acc == w_acc else v_preds)
print(f"\nBest ensemble per-class recall:")
for i in range(NUM_CLASSES):
    mask = labels_all == i
    r = (best_preds[mask] == i).float().mean().item() * 100
    print(f"  {classes[i]:6s}: {r:.0f}%  ({(best_preds[mask]==i).sum().item()}/{mask.sum().item()})")

# Save summary
summary = {
    'per_model': {k: {'acc': v[2], 'correct': int(v[2]*total)} for k, v in results.items()},
    'ensemble': {
        'avg_softmax': avg_acc,
        'weighted': w_acc,
        'hard_vote': v_acc,
    },
    'classes': classes,
}
with open(os.path.join(BASE, 'benchmark_summary.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print("\nSaved benchmark_summary.json")
