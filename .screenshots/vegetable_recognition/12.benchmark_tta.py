# -*- coding: utf-8 -*-
"""Test TTA variants + stronger ensemble to push accuracy."""
import os, sys, time, json
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE); os.chdir(BASE)

from web.app import (load_single_model, load_transfer_model,
                      DEFAULT_CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, DEVICE)

MODEL_DIR = os.path.join(BASE, 'models')
TEST_DIR  = os.path.join(BASE, 'vegetable_images_split', 'test')
classes = DEFAULT_CLASS_NAMES
NC = len(classes)

teacher, _, _ = load_single_model(os.path.join(MODEL_DIR, 'vegetable_classification_model.pth'))
student, _, _ = load_single_model(os.path.join(MODEL_DIR, 'distilled_vegetable_model.pth'))
resnet,  _, _, r_tf = load_transfer_model(os.path.join(MODEL_DIR, 'transfer_resnet_model.pth'))
alex,    _, _, a_tf = load_transfer_model(os.path.join(MODEL_DIR, 'transfer_alexnet_model.pth'))

cnn_tf = transforms.Compose([
    transforms.Resize((128, 128)), transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# ----- get logits with TTA -----
def tta_forward(model, tensor, modes):
    """modes: list of transforms to apply to tensor (already batched)"""
    probs = []
    for t in modes:
        t_t = t(tensor)
        with torch.no_grad():
            prob = F.softmax(model(t_t), dim=1)
        probs.append(prob)
    return torch.stack(probs).mean(dim=0)

# Basic transforms that don't break class semantics
TTA_NONE    = [lambda x: x]
TTA_FLIP    = [lambda x: x, lambda x: torch.flip(x, dims=[3])]  # horiz flip
TTA_HV      = [lambda x: x,
               lambda x: torch.flip(x, dims=[3]),
               lambda x: torch.flip(x, dims=[2]),
               lambda x: torch.flip(x, dims=[2,3])]  # 4 corners

# Center crops at different scales (semantic preserving)
TTA_CROP    = [lambda x: x]  # placeholder

def eval_model_tta(name, model, transform, tta_modes):
    ds = datasets.ImageFolder(TEST_DIR, transform)
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    total = len(ds)
    all_probs, all_labels = [], []
    t0 = time.time()
    with torch.no_grad():
        for x, y in loader:
            probs = tta_forward(model.to(DEVICE), x.to(DEVICE), tta_modes).cpu()
            all_probs.append(probs)
            all_labels.append(y)
    t1 = time.time()
    probs = torch.cat(all_probs)
    labels = torch.cat(all_labels)
    preds = probs.argmax(1)
    acc = (preds == labels).float().mean().item()
    per_class = []
    for i in range(NC):
        m = labels == i
        if m.sum().item() == 0: per_class.append('-')
        else:
            r = (preds[m] == i).float().mean().item()*100
            per_class.append(f"{r:.0f}%")
    print(f"\n{name:25s} TTA={len(tta_modes)} views  Acc={acc*100:5.1f}%  Time={t1-t0:.2f}s")
    print(f"  Per-class: {'  '.join(f'{c}:{p}' for c,p in zip(classes, per_class))}")
    return probs, labels, acc

print("=" * 75)
print("TTA benchmark (baseline=1 view, flip=2 views, hv=4 views)")
print("=" * 75)

P = {}  # probs dict

# ResNet18 — the strongest single model
P['resnet_base'], labels, _ = eval_model_tta('ResNet18 (base)', resnet, r_tf, TTA_NONE)
P['resnet_flip'],  _,    _  = eval_model_tta('ResNet18 + flip', resnet, r_tf, TTA_FLIP)
P['resnet_hv'],    _,    _  = eval_model_tta('ResNet18 + 4views', resnet, r_tf, TTA_HV)

# AlexNet
P['alex_base'],   _,    _  = eval_model_tta('AlexNet (base)',   alex,   a_tf,   TTA_NONE)
P['alex_flip'],   _,    _  = eval_model_tta('AlexNet + flip',   alex,   a_tf,   TTA_FLIP)

# CNN teachers
P['cnn_base'],    _,    _  = eval_model_tta('VegetableCNN',     teacher, cnn_tf, TTA_NONE)
P['distill_base'],_,    _  = eval_model_tta('Distilled',        student, cnn_tf, TTA_NONE)

# ----- ensemble with TTA-enabled models -----
print("\n" + "=" * 75)
print("Ensemble (each model already TTA-flipped)")
print("=" * 75)

total = labels.shape[0]

# Best ResNet18 + AlexNet (both TTA-flipped)
combos = {
    'ResNet18+AlexNet (flip)':    (P['resnet_flip'] + P['alex_flip']) / 2,
    'ResNet18+AlexNet (hv)':      (P['resnet_hv']   + P['alex_flip']) / 2,
    'ResNet18+AlexNet+CNN (flip)': (P['resnet_flip'] + P['alex_flip'] + P['cnn_base']) / 3,
    'All 4 (ResNet18x2)':         (P['resnet_flip']*2 + P['alex_flip'] + P['cnn_base'] + P['distill_base']) / 5,
    'ResNet18 4views only':        P['resnet_hv'],
}

best_acc, best_name, best_preds = 0, '', None
for name, prob in combos.items():
    preds = prob.argmax(1)
    acc = (preds == labels).float().mean().item()
    print(f"{name:35s} Acc={acc*100:.1f}%")
    if acc > best_acc:
        best_acc, best_name, best_preds = acc, name, preds

# Per-class for best
print(f"\nBest: {best_name} = {best_acc*100:.1f}%")
print("Per-class breakdown:")
for i in range(NC):
    m = labels == i
    r = (best_preds[m] == i).float().mean().item()*100
    print(f"  {classes[i]:6s}: {r:.0f}%  ({(best_preds[m]==i).sum().item()}/{m.sum().item()})")
