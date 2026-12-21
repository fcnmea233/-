# -*- coding: utf-8 -*-
"""Quick benchmark: manual load new ResNet18 better + ensemble."""
import os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE); os.chdir(BASE)
from web.app import load_single_model, load_transfer_model, DEFAULT_CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, DEVICE

MODEL_DIR = os.path.join(BASE, 'models')
TEST_DIR  = os.path.join(BASE, 'vegetable_images_split', 'test')
classes = DEFAULT_CLASS_NAMES
NC = len(classes)

# --- OLD models ---
print("Loading old models...")
old_resnet, _, _, old_tf = load_transfer_model(os.path.join(MODEL_DIR, 'transfer_resnet_model.pth'))
alex, _, _, a_tf = load_transfer_model(os.path.join(MODEL_DIR, 'transfer_alexnet_model.pth'))
teacher, _, _ = load_single_model(os.path.join(MODEL_DIR, 'vegetable_classification_model.pth'))
student, _, _ = load_single_model(os.path.join(MODEL_DIR, 'distilled_vegetable_model.pth'))

# --- NEW ResNet18 better (manual build with correct fc structure) ---
print("Loading NEW ResNet18 better (manual)...")
ckpt = torch.load(os.path.join(MODEL_DIR, 'transfer_resnet_model_better.pth'),
                  map_location=DEVICE, weights_only=False)
new_net = models.resnet18(weights=None)
# training script uses nn.Sequential(Dropout, Linear) → fc.0 is Dropout, fc.1 is Linear
new_net.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(new_net.fc.in_features, NC),
)
new_net.load_state_dict(ckpt['model_state_dict'])
new_net.eval()
new_net.to(DEVICE)
new_tf = transforms.Compose([
    transforms.Resize((ckpt.get('img_size', 224), ckpt.get('img_size', 224))),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
print(f"  OK!  img_size={ckpt.get('img_size')}, best_acc={ckpt.get('best_test_acc')}, best_epoch={ckpt.get('best_epoch')}")

cnn_tf = transforms.Compose([
    transforms.Resize((128, 128)), transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

def tta_forward(model, tensor):
    with torch.no_grad():
        p1 = F.softmax(model(tensor), dim=1)
        p2 = F.softmax(model(torch.flip(tensor, dims=[3])), dim=1)
    return (p1 + p2) / 2

def eval_model(name, model, transform):
    ds = datasets.ImageFolder(TEST_DIR, transform)
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    total = len(ds)
    probs, labels = [], []
    t0 = time.time()
    for x, y in loader:
        probs.append(tta_forward(model.to(DEVICE), x.to(DEVICE)).cpu())
        labels.append(y)
    t1 = time.time()
    probs = torch.cat(probs); labels = torch.cat(labels)
    preds = probs.argmax(1)
    acc = (preds == labels).float().mean().item()
    print(f"\n{name:25s} Acc={acc*100:5.1f}%  ({int(acc*total)}/{total})  Time={t1-t0:.2f}s")
    for i, c in enumerate(classes):
        m = labels == i
        r = (preds[m] == i).float().mean().item()*100
        print(f"  {c:6s}: {r:.0f}%  ({(preds[m]==i).sum().item()}/{m.sum().item()})")
    return probs, labels, acc

print("=" * 70)
P = {}
labels_used = None
for name, model, tf in [
    ('Old ResNet18 160x160', old_resnet, old_tf),
    ('New ResNet18 224x224', new_net,   new_tf),
    ('AlexNet',             alex,       a_tf),
    ('VegetableCNN',        teacher,    cnn_tf),
    ('Distilled',           student,    cnn_tf),
]:
    p, l, a = eval_model(name, model, tf)
    P[name] = p
    if labels_used is None: labels_used = l

# ---- ensemble ----
print("\n" + "=" * 70)
print("Ensemble comparisons")
total = labels_used.shape[0]

combos = [
    ('New x2 + Alex + CNN + Distill', (2*P['New ResNet18 224x224'] + P['AlexNet'] + P['VegetableCNN'] + P['Distilled']) / 5),
    ('Old x2 + Alex + CNN + Distill', (2*P['Old ResNet18 160x160'] + P['AlexNet'] + P['VegetableCNN'] + P['Distilled']) / 5),
    ('New + Old + Alex avg',          (P['New ResNet18 224x224'] + P['Old ResNet18 160x160'] + P['AlexNet']) / 3),
    ('New + Alex avg',                (P['New ResNet18 224x224'] + P['AlexNet']) / 2),
]

best_acc, best_name, best_preds = 0, '', None
for name, prob in combos:
    preds = prob.argmax(1)
    acc = (preds == labels_used).float().mean().item()
    marker = ' ★★★' if acc > best_acc else ''
    if acc > best_acc:
        best_acc, best_name, best_preds = acc, name, preds
    print(f"\n{name:30s} Acc={acc*100:5.1f}%  ({int(acc*total)}/{total}){marker}")

print(f"\n{'='*70}\nBEST: {best_name} = {best_acc*100:.1f}%")
print("Per-class breakdown:")
for i, c in enumerate(classes):
    m = labels_used == i
    r = (best_preds[m] == i).float().mean().item()*100
    print(f"  {c:6s}: {r:.0f}%  ({(best_preds[m]==i).sum().item()}/{m.sum().item()})")
