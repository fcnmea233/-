# -*- coding: utf-8 -*-
"""
蔬菜图像分类系统 · Web 版后端（waitress 稳定运行模式）

启动（在 vegetable_recognition 目录下）：
    .\\.venv\\Scripts\\python.exe web\\app.py
    或双击 start_web.bat（带自动重启，推荐长期运行）
浏览器访问：http://127.0.0.1:5000（端口被占用时自动顺延，日志会打印实际地址）

账号来自 user_info.txt（默认 admin / 123456）
模型（5 个）：教师 CNN、学生蒸馏、ResNet18 迁移、AlexNet 迁移、自建 VGG（VGGNet-Mini）
"""

import argparse
import base64
import io
import json
import logging
import logging.handlers
import os
import re
import socket
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime

import torch
import torch.nn as nn
from flask import (Flask, jsonify, redirect, render_template, request,
                   send_from_directory, session, url_for)
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from werkzeug.exceptions import HTTPException
from werkzeug.security import check_password_hash, generate_password_hash

try:
    from waitress import serve
except ImportError:      # 未安装 waitress 时退回 Flask 内置服务器
    serve = None

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
TEACHER_PATH = os.path.join(MODEL_DIR, 'vegetable_classification_model.pth')
STUDENT_PATH = os.path.join(MODEL_DIR, 'distilled_vegetable_model.pth')
TRANSFER_PATH = os.path.join(MODEL_DIR, 'transfer_resnet_model.pth')
ALEXNET_PATH = os.path.join(MODEL_DIR, 'transfer_alexnet_model.pth')
VGG_PATH = os.path.join(MODEL_DIR, 'vgg_model.pth')
USER_INFO_PATH = os.path.join(BASE_DIR, 'user_info.txt')
TEST_DIR = os.path.join(BASE_DIR, 'vegetable_images_split', 'test')

# 百科 / 菜谱 / 业务数据
DATA_DIR = os.path.join(WEB_DIR, 'data')
KNOWLEDGE_PATH = os.path.join(DATA_DIR, 'knowledge.json')
RECIPES_PATH = os.path.join(DATA_DIR, 'recipes.json')
DB_PATH = os.path.join(DATA_DIR, 'app.db')
UPLOAD_DIR = os.path.join(DATA_DIR, 'uploads')
AVATAR_DIR = os.path.join(DATA_DIR, 'avatars')

IMG_SIZE = 128
BATCH_SIZE = 16
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEFAULT_CLASS_NAMES = ["土豆", "手机", "番茄", "胡萝卜", "茄子", "西兰花", "青椒", "黄瓜"]

# ---------- 日志：控制台 + 滚动文件，便于长期运行排查 ----------
LOG_DIR = os.path.join(WEB_DIR, 'logs')
os.makedirs(LOG_DIR, exist_ok=True)
logger = logging.getLogger('vegetable-web')
logger.setLevel(logging.INFO)
if not logger.handlers:
    _fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
    _file_handler = logging.handlers.RotatingFileHandler(
        os.path.join(LOG_DIR, 'app.log'), maxBytes=2 * 1024 * 1024,
        backupCount=3, encoding='utf-8')
    _file_handler.setFormatter(_fmt)
    _stream_handler = logging.StreamHandler()
    _stream_handler.setFormatter(_fmt)
    logger.addHandler(_file_handler)
    logger.addHandler(_stream_handler)
    logger.propagate = False     # 避免被 Flask/waitress 的根日志再输出一遍


def load_secret_key():
    """把 session 密钥持久化，避免每次重启后登录态失效"""
    path = os.path.join(WEB_DIR, '.secret')
    try:
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                key = f.read().strip()
            if key:
                return key
        key = os.urandom(24).hex()
        with open(path, 'w', encoding='utf-8') as f:
            f.write(key)
        return key
    except Exception as e:
        logger.warning('生成 session 密钥失败，使用临时密钥：%s', e)
        return 'vegetable-recognition-web-fallback-key'


app = Flask(__name__)
app.secret_key = load_secret_key()
app.config['MAX_CONTENT_LENGTH'] = 300 * 1024 * 1024  # 单次请求上限 300MB（AlexNet 模型约 218MB）
app.config['JSON_AS_ASCII'] = False

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# CPU 推理串行化：避免并发请求把 CPU 打满导致响应变慢甚至超时
INFER_LOCK = threading.Lock()


def tta_prob(model, tensor):
    """TTA（测试时增强）：原图 + 水平翻转各前向一次，对 softmax 概率取平均

    蔬菜左右翻转后语义不变，两条预测路径求平均能抵消单视角的偏差，
    让 top1 更稳定、置信度更高。
    """
    prob = torch.softmax(model(tensor), dim=1)
    prob_flip = torch.softmax(model(torch.flip(tensor, dims=[3])), dim=1)
    return (prob + prob_flip) / 2.0


class VegetableCNN(nn.Module):
    """与 3.train_cnn.py 完全一致的结构"""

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


def load_single_model(path):
    """加载单个模型，返回 (model, class_names, meta)，失败返回 (None, [], {})"""
    if not os.path.exists(path):
        logger.warning('模型文件不存在：%s', path)
        return None, [], {}
    try:
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
        class_names = checkpoint.get('class_names') or DEFAULT_CLASS_NAMES
        model = VegetableCNN(num_classes=len(class_names))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(DEVICE)
        model.eval()
        meta = {
            'file': os.path.basename(path),
            'accuracy': checkpoint.get('final_accuracy', checkpoint.get('best_test_acc')),
            'epochs': checkpoint.get('epochs', checkpoint.get('epoch')),
            'temperature': checkpoint.get('temperature'),
            'alpha': checkpoint.get('alpha'),
            'teacher_acc': checkpoint.get('teacher_acc'),
        }
        logger.info('已加载模型 %s | 类别：%s', os.path.basename(path), class_names)
        return model, class_names, meta
    except Exception as e:
        logger.exception('模型加载失败（%s）：%s', path, e)
        return None, [], {}


TEACHER_MODEL, TEACHER_CLASSES, TEACHER_META = load_single_model(TEACHER_PATH)
STUDENT_MODEL, STUDENT_CLASSES, STUDENT_META = load_single_model(STUDENT_PATH)


def load_transfer_model(path):
    """加载迁移学习模型（ResNet18 / AlexNet），返回 (model, class_names, meta, transform)"""
    if not os.path.exists(path):
        logger.warning('迁移学习模型不存在：%s', path)
        return None, [], {}, None
    try:
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
        class_names = checkpoint.get('class_names') or DEFAULT_CLASS_NAMES
        img_size = checkpoint.get('img_size', 160)
        arch = checkpoint.get('arch', 'resnet18')

        if arch == 'alexnet':
            net = models.alexnet(weights=None)
            net.classifier[6] = nn.Linear(net.classifier[6].in_features, len(class_names))
        else:
            net = models.resnet18(weights=None)
            # 兼容两种 fc 结构：纯 Linear（旧模型）或 Sequential(Dropout, Linear)（新模型）
            has_seq = any(k.startswith('fc.1.') for k in checkpoint['model_state_dict'].keys())
            if has_seq:
                net.fc = nn.Sequential(
                    nn.Dropout(0.3),
                    nn.Linear(net.fc.in_features, len(class_names)),
                )
            else:
                net.fc = nn.Linear(net.fc.in_features, len(class_names))

        net.load_state_dict(checkpoint['model_state_dict'])
        net.to(DEVICE)
        net.eval()

        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        meta = {
            'file': os.path.basename(path),
            'accuracy': checkpoint.get('best_test_acc', checkpoint.get('final_accuracy')),
            'epochs': checkpoint.get('epochs'),
            'best_epoch': checkpoint.get('best_epoch'),
            'arch': arch,
            'img_size': img_size,
        }
        logger.info('已加载迁移学习模型 %s（%s） | 类别：%s', os.path.basename(path), arch, class_names)
        return net, class_names, meta, transform
    except Exception as e:
        logger.exception('迁移学习模型加载失败（%s）：%s', path, e)
        return None, [], {}, None


TRANSFER_MODEL, TRANSFER_CLASSES, TRANSFER_META, TRANSFER_TRANSFORM = load_transfer_model(TRANSFER_PATH)
ALEXNET_MODEL, ALEXNET_CLASSES, ALEXNET_META, ALEXNET_TRANSFORM = load_transfer_model(ALEXNET_PATH)


class VGGMini(nn.Module):
    """与 14.train_vgg.py 完全一致的结构（自建 VGG 风格网络，第 5 个模型）"""

    def __init__(self, num_classes=8):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.10),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.15),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.20),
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
        x = self.pool(self.features(x))
        return self.classifier(x)


def load_vgg_model(path):
    """加载自建 VGG 模型，返回 (model, class_names, meta, transform)"""
    if not os.path.exists(path):
        logger.warning('VGG 模型不存在：%s', path)
        return None, [], {}, None
    try:
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
        class_names = checkpoint.get('class_names') or DEFAULT_CLASS_NAMES
        img_size = checkpoint.get('img_size', IMG_SIZE)
        net = VGGMini(num_classes=len(class_names))
        net.load_state_dict(checkpoint['model_state_dict'])
        net.to(DEVICE)
        net.eval()
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        meta = {
            'file': os.path.basename(path),
            'accuracy': checkpoint.get('best_test_acc', checkpoint.get('final_accuracy')),
            'epochs': checkpoint.get('epochs'),
            'best_epoch': checkpoint.get('best_epoch'),
            'arch': 'VGGNet-Mini',
            'img_size': img_size,
        }
        logger.info('已加载自建 VGG 模型 %s | 类别：%s', os.path.basename(path), class_names)
        return net, class_names, meta, transform
    except Exception as e:
        logger.exception('自建 VGG 模型加载失败（%s）：%s', path, e)
        return None, [], {}, None


VGG_MODEL, VGG_CLASSES, VGG_META, VGG_TRANSFORM = load_vgg_model(VGG_PATH)

CLASS_NAMES = TEACHER_CLASSES or STUDENT_CLASSES or DEFAULT_CLASS_NAMES

# 两个模型类别顺序不一致时不允许做集成，避免同一索引含义错位
ENSEMBLE_OK = bool(TEACHER_MODEL is not None and STUDENT_MODEL is not None
                   and TEACHER_CLASSES == STUDENT_CLASSES)

ACCURACY_CACHE = {}
ACCURACY_LOCK = threading.Lock()


def load_user_info(path=USER_INFO_PATH):
    """读取账号文件，兼容 admin:123456 / admin / 123456 / admin 123456"""
    users = {}
    if not os.path.exists(path):
        return {'admin': '123456'}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = [p for p in re.split(r'[:/\s]+', line) if p]
            if len(parts) == 2:
                users[parts[0]] = parts[1]
    if not users:
        users['admin'] = '123456'
    return users


USERS = load_user_info()


def load_json(path, default):
    try:
        with open(path, 'r', encoding='utf-8-sig') as f:
            return json.load(f)
    except Exception as e:
        logger.warning('读取数据文件失败（%s）：%s', path, e)
        return default


KNOWLEDGE = load_json(KNOWLEDGE_PATH, {})
RECIPES = load_json(RECIPES_PATH, {})

# 百科/菜谱的展示顺序：排除干扰类「手机」，其余按类别顺序
VEGETABLE_NAMES = [n for n in CLASS_NAMES if n in KNOWLEDGE and n != '手机']

# 相似蔬菜对比用的「一眼区分」提示：帮助用户判断模型的候选类别是否合理
SIMILAR_HINTS = {
    '番茄': '果形圆润多汁、皮薄，切开有大量籽与汁液，以红/粉红为主',
    '黄瓜': '细长带刺、表皮深绿，断面水分多、籽排成整齐两列',
    '胡萝卜': '长锥形橙红色根茎，表皮光滑，切面有明显的浅色芯部',
    '青椒': '灯笼形、表皮光滑发亮，蒂部青绿，内部中空带籽',
    '土豆': '椭圆或不规则块茎，土黄皮带芽眼，切面乳白偏黄',
    '西兰花': '绿色花球，由密集小花蕾组成，茎粗、颜色深绿',
    '茄子': '长卵形、紫黑表皮发亮，带萼片，切面为海绵状肉质',
    '手机': '矩形平面、有屏幕与边框，非食用类别（训练集干扰类）',
}


def similar_items(top3):
    """把 top3 概率结果扩展成对比卡片数据（类别 / 置信度 / 区分提示 / 百科联动）"""
    return [{
        'label': item['label'],
        'prob': item['prob'],
        'hint': SIMILAR_HINTS.get(item['label'], '暂无该类的区分提示'),
        'has_wiki': item['label'] in KNOWLEDGE,
    } for item in top3]


# ---------- 模型管理（管理端）：槽位、热重载、信息汇总 ----------
MODEL_SLOTS = {
    'teacher': {'title': '教师 CNN', 'file': os.path.basename(TEACHER_PATH), 'kind': 'cnn'},
    'student': {'title': '学生蒸馏', 'file': os.path.basename(STUDENT_PATH), 'kind': 'cnn'},
    'transfer': {'title': '迁移学习 ResNet18', 'file': os.path.basename(TRANSFER_PATH),
                 'kind': 'transfer'},
    'alexnet': {'title': '迁移学习 AlexNet', 'file': os.path.basename(ALEXNET_PATH),
                'kind': 'transfer'},
    'vgg': {'title': '自建 VGG 网络', 'file': os.path.basename(VGG_PATH), 'kind': 'vgg'},
}


def refresh_model_globals():
    """槽位模型变化后，重算依赖模型状态的全局量"""
    global CLASS_NAMES, ENSEMBLE_OK, VEGETABLE_NAMES, ACCURACY_CACHE
    CLASS_NAMES = TEACHER_CLASSES or STUDENT_CLASSES or DEFAULT_CLASS_NAMES
    ENSEMBLE_OK = bool(TEACHER_MODEL is not None and STUDENT_MODEL is not None
                       and TEACHER_CLASSES == STUDENT_CLASSES)
    VEGETABLE_NAMES = [n for n in CLASS_NAMES if n in KNOWLEDGE and n != '手机']
    ACCURACY_CACHE = {}


def reload_slot(slot):
    """从磁盘重新加载指定槽位的模型，成功后同步全局状态"""
    global TEACHER_MODEL, TEACHER_CLASSES, TEACHER_META
    global STUDENT_MODEL, STUDENT_CLASSES, STUDENT_META
    global TRANSFER_MODEL, TRANSFER_CLASSES, TRANSFER_META, TRANSFER_TRANSFORM
    global ALEXNET_MODEL, ALEXNET_CLASSES, ALEXNET_META, ALEXNET_TRANSFORM
    global VGG_MODEL, VGG_CLASSES, VGG_META, VGG_TRANSFORM

    path = os.path.join(MODEL_DIR, MODEL_SLOTS[slot]['file'])
    kind = MODEL_SLOTS[slot]['kind']
    if kind == 'cnn':
        model, classes, meta = load_single_model(path)
        transform = None
    elif kind == 'vgg':
        model, classes, meta, transform = load_vgg_model(path)
    else:
        model, classes, meta, transform = load_transfer_model(path)

    if model is None:
        return False

    if slot == 'teacher':
        TEACHER_MODEL, TEACHER_CLASSES, TEACHER_META = model, classes, meta
    elif slot == 'student':
        STUDENT_MODEL, STUDENT_CLASSES, STUDENT_META = model, classes, meta
    elif slot == 'transfer':
        TRANSFER_MODEL, TRANSFER_CLASSES, TRANSFER_META = model, classes, meta
        TRANSFER_TRANSFORM = transform
    elif slot == 'vgg':
        VGG_MODEL, VGG_CLASSES, VGG_META, VGG_TRANSFORM = model, classes, meta, transform
    else:
        ALEXNET_MODEL, ALEXNET_CLASSES, ALEXNET_META = model, classes, meta
        ALEXNET_TRANSFORM = transform

    refresh_model_globals()
    return True


def slot_info(slot):
    """模型管理页展示用：文件信息 + 运行状态"""
    cfg = MODEL_SLOTS[slot]
    path = os.path.join(MODEL_DIR, cfg['file'])
    model_meta = {
        'teacher': (TEACHER_MODEL, TEACHER_META),
        'student': (STUDENT_MODEL, STUDENT_META),
        'transfer': (TRANSFER_MODEL, TRANSFER_META),
        'alexnet': (ALEXNET_MODEL, ALEXNET_META),
        'vgg': (VGG_MODEL, VGG_META),
    }
    model, meta = model_meta[slot]
    exists = os.path.exists(path)
    stat = os.stat(path) if exists else None
    return {
        'slot': slot,
        'title': cfg['title'],
        'file': cfg['file'],
        'kind': cfg['kind'],
        'exists': exists,
        'size_mb': round(stat.st_size / 1024 / 1024, 2) if stat else None,
        'mtime': datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M') if stat else None,
        'loaded': model is not None,
        'arch': (meta or {}).get('arch'),
        'accuracy': (meta or {}).get('accuracy'),
        'epochs': (meta or {}).get('epochs'),
        'params': sum(p.numel() for p in model.parameters()) if model is not None else None,
    }


# ---------- 菜谱自动生成（管理端上传菜名 → 生成完整菜谱） ----------
RECIPE_LOCK = threading.Lock()
KNOWLEDGE_LOCK = threading.Lock()

# 主料默认用量，按蔬菜给出更贴近实际的分量
MAIN_AMOUNT = {'番茄': '2 个', '黄瓜': '2 根', '胡萝卜': '2 根',
               '青椒': '3 个', '土豆': '2 个', '西兰花': '1 颗', '茄子': '2 根'}

# 常见搭配配料：生成「所需食材」时取前 3 项
PAIRINGS = {
    '番茄': ['鸡蛋 2 个', '葱花少许', '蒜末 5 g'],
    '黄瓜': ['蒜末 5 g', '干辣椒 2 个', '香醋 5 ml'],
    '胡萝卜': ['瘦肉片 100 g', '蒜末 5 g', '葱花少许'],
    '青椒': ['瘦肉丝 100 g', '蒜末 5 g', '生抽 5 ml'],
    '土豆': ['小米椒 2 个', '蒜末 5 g', '香醋 5 ml'],
    '西兰花': ['蒜末 8 g', '胡萝卜片少许', '蚝油 5 ml'],
    '茄子': ['蒜末 8 g', '青椒 1 个', '生抽 8 ml'],
}

# 烹饪方式 → (难度, 耗时, 关键动作)；按关键词匹配，未命中默认「炒」
COOK_STYLES = {
    '炖': ('中等', '45 分钟', '小火慢炖至软烂入味'),
    '焖': ('中等', '40 分钟', '加盖焖至汤汁浓稠'),
    '汤': ('简单', '25 分钟', '中火煮至食材熟透'),
    '羹': ('中等', '30 分钟', '边搅边煮至微稠'),
    '蒸': ('简单', '20 分钟', '水开后大火蒸熟'),
    '凉拌': ('简单', '15 分钟', '焯水过凉后拌匀'),
    '拌': ('简单', '15 分钟', '调好料汁拌匀入味'),
    '烤': ('中等', '30 分钟', '烤约 20 分钟至边缘微焦'),
    '煎': ('简单', '15 分钟', '中小火煎至两面金黄'),
    '炒': ('简单', '10 分钟', '大火快炒至断生'),
}

RECIPE_STEPS = {
    '炒': ['{veg}洗净切好，{pair}备齐',
           '热锅放油，下{sauce}爆香',
           '倒入{veg}，{verb}',
           '加盐、生抽调味，翻炒均匀后出锅装盘'],
    '炖': ['{veg}切块，{pair}备好',
           '锅中放油，下{sauce}炒出香味',
           '加入{veg}翻炒上色，倒入没过食材的热水',
           '大火烧开后转小火，{verb}，最后加盐调味收汁'],
    '焖': ['{veg}切块，{pair}备好',
           '热锅放油，下{sauce}炒香',
           '放入{veg}翻炒均匀，加生抽和少量热水',
           '加盖{verb}，出锅前撒葱花'],
    '汤': ['{veg}洗净切块，{pair}备好',
           '锅中加清水烧开，放入{veg}和配料',
           '{verb}，撇去浮沫',
           '加盐、香油调味，撒葱花即可'],
    '羹': ['{veg}切小丁，{pair}备好',
           '锅中加水烧开，下{veg}煮 5 分钟',
           '淋入水淀粉，{verb}',
           '加盐、白胡椒调味，撒香菜出锅'],
    '蒸': ['{veg}洗净改刀，摆入盘中',
           '蒜末加生抽、香油调成料汁，淋在{veg}上',
           '{verb}约 8~10 分钟',
           '出锅撒葱花，淋少许热油提香'],
    '凉拌': ['{veg}洗净切丝或切片，{pair}备好',
             '{veg}焯水 1 分钟后过凉水沥干',
             '加蒜末、生抽、香醋、香油调成料汁',
             '{verb}，冷藏 10 分钟更入味'],
    '拌': ['{veg}洗净切好，{pair}备好',
           '{veg}焯水后过凉沥干',
           '调入生抽、香醋、香油和蒜末',
           '{verb}，装盘即可'],
    '烤': ['{veg}切块，加橄榄油、盐、黑胡椒拌匀',
           '{pair}铺在烤盘底部，放上{veg}',
           '烤箱 200℃ 预热后放入，{verb}',
           '出炉撒香草碎或熟芝麻即可'],
    '煎': ['{veg}切片，用厨房纸吸干表面水分',
           '{pair}备好，可调成蘸汁',
           '平底锅少油，{verb}',
           '撒盐和黑胡椒，搭配蘸汁食用'],
}


def detect_vegetable(name):
    """从菜名里推断所属蔬菜（先匹配类别名，再匹配别名），无法判断返回 None"""
    for veg in VEGETABLE_NAMES:
        if veg in name:
            return veg
        alias = KNOWLEDGE.get(veg, {}).get('alias', '')
        for item in re.split(r'[、,，/]', alias):
            item = item.strip()
            if len(item) >= 2 and item in name:
                return veg
    return None


def build_recipe(name, veg):
    """按菜名 + 蔬菜类别生成一条结构化菜谱（食材 / 步骤 / 难度 / 耗时 / 技巧）"""
    method = '炒'
    for key in ('炖', '焖', '汤', '羹', '蒸', '凉拌', '拌', '烤', '煎'):
        if key in name:
            method = key
            break
    difficulty, cost_time, verb = COOK_STYLES[method]

    pair = PAIRINGS.get(veg, ['蒜末 5 g', '葱花少许'])
    ingredients = [f'{veg} {MAIN_AMOUNT.get(veg, "适量")}'] + pair[:3] + ['盐 2 g', '生抽 5 ml', '食用油 15 ml']
    sauce = pair[0].split(' ')[0] if pair else '蒜末'
    steps = [tpl.format(veg=veg, pair='、'.join(pair[:2]), sauce=sauce, verb=verb)
             for tpl in RECIPE_STEPS[method]]

    tips = KNOWLEDGE.get(veg, {}).get('tips') or []
    return {
        'name': name,
        'difficulty': difficulty,
        'time': cost_time,
        'ingredients': ingredients,
        'steps': steps,
        'tips': tips[0] if tips else f'选购{veg}时挑新鲜无破损的，成菜口感更好。',
    }


def parse_recipe_names(text):
    """把上传内容按行拆成菜名，去掉序号、项目符号与空行"""
    names = []
    for raw in (text or '').replace('\r\n', '\n').split('\n'):
        line = raw.strip().lstrip('-*•·').strip()
        line = re.sub(r'^\d+[.、)）]\s*', '', line)
        if not line or line.startswith('#'):
            continue
        names.append(line[:30])
    return names


def save_recipes():
    """把内存中的菜谱库写回 recipes.json，保证重启后仍在"""
    with open(RECIPES_PATH, 'w', encoding='utf-8') as f:
        json.dump(RECIPES, f, ensure_ascii=False, indent=2)


def save_knowledge():
    """把内存中的蔬菜百科写回 knowledge.json，保证重启后仍在"""
    with open(KNOWLEDGE_PATH, 'w', encoding='utf-8') as f:
        json.dump(KNOWLEDGE, f, ensure_ascii=False, indent=2)


# ---------- SQLite：用户 / 设置 / 识别记录 / 收藏 / 反馈 ----------
SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    nickname TEXT,
    avatar TEXT,
    role TEXT DEFAULT 'user',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS user_settings (
    user_id INTEGER PRIMARY KEY,
    auto_save INTEGER NOT NULL DEFAULT 1,
    default_mode TEXT NOT NULL DEFAULT 'transfer'
);
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    label TEXT NOT NULL,
    confidence REAL NOT NULL,
    mode TEXT NOT NULL,
    image TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS favorites (
    user_id INTEGER NOT NULL,
    vegetable TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (user_id, vegetable)
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def get_db():
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def now_text():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def init_db():
    """建表 + 把 user_info.txt 里的账号初始化进数据库（已存在则跳过）"""
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(AVATAR_DIR, exist_ok=True)
    with closing(get_db()) as conn:
        conn.executescript(SCHEMA)
        # 旧库补字段：头像列是后加的，已存在的库用 ALTER TABLE 兼容
        columns = {row['name'] for row in conn.execute('PRAGMA table_info(users)')}
        if 'avatar' not in columns:
            conn.execute('ALTER TABLE users ADD COLUMN avatar TEXT')
        if 'role' not in columns:
            conn.execute("ALTER TABLE users ADD COLUMN role TEXT DEFAULT 'user'")
        for name, pwd in USERS.items():
            if conn.execute('SELECT id FROM users WHERE username=?', (name,)).fetchone():
                continue
            cur = conn.execute(
                'INSERT INTO users (username, password_hash, nickname, role, created_at) '
                'VALUES (?,?,?,?,?)',
                (name, generate_password_hash(pwd), name,
                 'admin' if name.lower() == 'admin' else 'user', now_text()))
            conn.execute('INSERT INTO user_settings (user_id) VALUES (?)', (cur.lastrowid,))
        # 兼容旧库：admin 账号固定为管理员角色
        conn.execute("UPDATE users SET role='admin' WHERE lower(username)='admin'")
        conn.commit()


def get_settings(uid):
    """读取用户设置，缺省为：自动保存记录开、默认 ResNet18"""
    row = None
    if uid:
        with closing(get_db()) as conn:
            row = conn.execute(
                'SELECT auto_save, default_mode FROM user_settings WHERE user_id=?',
                (uid,)).fetchone()
    if row is None:
        return {'auto_save': True, 'default_mode': 'transfer'}
    return {'auto_save': bool(row['auto_save']), 'default_mode': row['default_mode']}


def current_uid():
    """取当前登录用户 id；老会话（只有用户名）会自动补查一次"""
    uid = session.get('uid')
    if uid:
        return uid
    name = session.get('user')
    if not name:
        return None
    with closing(get_db()) as conn:
        row = conn.execute('SELECT id FROM users WHERE username=?', (name,)).fetchone()
    if row:
        session['uid'] = row['id']
        return row['id']
    return None


def save_history(uid, image, label, confidence, mode):
    """保存一条识别记录与缩略图，返回记录 id"""
    filename = f"{uid}_{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
    thumb = image.convert('RGB').copy()
    thumb.thumbnail((480, 480))          # 记录页只做回看，不需要原图
    thumb.save(os.path.join(UPLOAD_DIR, filename), 'JPEG', quality=85)
    with closing(get_db()) as conn:
        cur = conn.execute(
            'INSERT INTO history (user_id, label, confidence, mode, image, created_at) '
            'VALUES (?,?,?,?,?,?)',
            (uid, label, confidence, mode, filename, now_text()))
        conn.commit()
        return cur.lastrowid


def favorite_set(uid):
    with closing(get_db()) as conn:
        rows = conn.execute('SELECT vegetable FROM favorites WHERE user_id=?', (uid,)).fetchall()
    return {row['vegetable'] for row in rows}


init_db()



def login_required(view):
    def wrapper(*args, **kwargs):
        if not session.get('user'):
            return redirect(url_for('login_page'))
        return view(*args, **kwargs)
    wrapper.__name__ = view.__name__
    return wrapper


def current_role():
    """当前登录用户角色（admin / user），未登录返回 None"""
    uid = current_uid()
    if not uid:
        return None
    with closing(get_db()) as conn:
        row = conn.execute('SELECT role FROM users WHERE id=?', (uid,)).fetchone()
    return (row['role'] or 'user') if row else None


def admin_required(view):
    """管理端：未登录跳管理端登录，非管理员回用户端首页"""
    def wrapper(*args, **kwargs):
        if not session.get('user'):
            return redirect(url_for('login_page', role='admin'))
        if current_role() != 'admin':
            return redirect(url_for('index'))
        return view(*args, **kwargs)
    wrapper.__name__ = view.__name__
    return wrapper


def predict(image, mode):
    """对 PIL 图片做预测，返回 (类别, 置信度, top3)

    mode:
        teacher   — VegetableCNN
        student   — Distilled CNN
        ensemble  — teacher + student 平均
        transfer  — ResNet18（单模）
        alexnet   — AlexNet（单模）
        vgg       — 自建 VGGNet-Mini（单模）
        fused     — 最优融合: ResNet18 x2 + AlexNet + VGG + CNN + Distilled（推荐）
    """
    rgb = image.convert('RGB')

    with INFER_LOCK:
        with torch.no_grad():
            if mode == 'teacher' and TEACHER_MODEL is not None:
                prob = tta_prob(TEACHER_MODEL, TRANSFORM(rgb).unsqueeze(0).to(DEVICE))
                names = CLASS_NAMES
            elif mode == 'student' and STUDENT_MODEL is not None:
                prob = tta_prob(STUDENT_MODEL, TRANSFORM(rgb).unsqueeze(0).to(DEVICE))
                names = CLASS_NAMES
            elif mode == 'ensemble' and ENSEMBLE_OK:
                tensor = TRANSFORM(rgb).unsqueeze(0).to(DEVICE)
                prob = (tta_prob(TEACHER_MODEL, tensor)
                        + tta_prob(STUDENT_MODEL, tensor)) / 2.0
                names = CLASS_NAMES
            elif mode == 'transfer' and TRANSFER_MODEL is not None:
                prob = tta_prob(TRANSFER_MODEL,
                                TRANSFER_TRANSFORM(rgb).unsqueeze(0).to(DEVICE))
                names = TRANSFER_CLASSES
            elif mode == 'alexnet' and ALEXNET_MODEL is not None:
                prob = tta_prob(ALEXNET_MODEL,
                                ALEXNET_TRANSFORM(rgb).unsqueeze(0).to(DEVICE))
                names = ALEXNET_CLASSES
            elif mode == 'vgg' and VGG_MODEL is not None:
                prob = tta_prob(VGG_MODEL,
                                VGG_TRANSFORM(rgb).unsqueeze(0).to(DEVICE))
                names = VGG_CLASSES
            elif mode == 'fused':
                # Best ensemble: ResNet18 x2 + AlexNet + VGG + Teacher + Distilled
                # All models must share same class order
                missing = []
                if TRANSFER_MODEL is None: missing.append('ResNet18')
                if ALEXNET_MODEL is None: missing.append('AlexNet')
                if VGG_MODEL is None: missing.append('VGGNet-Mini')
                if TEACHER_MODEL is None: missing.append('Teacher CNN')
                if STUDENT_MODEL is None: missing.append('Distilled')
                if missing:
                    raise RuntimeError(f'融合模式需要所有模型，但缺失：{missing}')
                if (TRANSFER_CLASSES != CLASS_NAMES or ALEXNET_CLASSES != CLASS_NAMES
                        or VGG_CLASSES != CLASS_NAMES):
                    raise RuntimeError('融合模式要求所有模型类别顺序一致')

                p_resnet = tta_prob(TRANSFER_MODEL,
                                    TRANSFER_TRANSFORM(rgb).unsqueeze(0).to(DEVICE))
                p_alex   = tta_prob(ALEXNET_MODEL,
                                    ALEXNET_TRANSFORM(rgb).unsqueeze(0).to(DEVICE))
                p_vgg    = tta_prob(VGG_MODEL,
                                    VGG_TRANSFORM(rgb).unsqueeze(0).to(DEVICE))
                tensor_cnn = TRANSFORM(rgb).unsqueeze(0).to(DEVICE)
                p_teach  = tta_prob(TEACHER_MODEL,  tensor_cnn)
                p_stud   = tta_prob(STUDENT_MODEL,  tensor_cnn)

                # weighted: ResNet18 x5, others x1 → sum=9
                # verified on 240-img test set (with TTA): 92.92% (ResNet18 alone 91.25%)
                prob = (5 * p_resnet + p_alex + p_vgg + p_teach + p_stud) / 9.0
                names = CLASS_NAMES
            else:
                raise RuntimeError('所选模式对应的模型未加载')

        prob = prob[0]
        confidence, pred_idx = torch.max(prob, 0)

        top_k = min(3, prob.size(0))
        top_prob, top_idx = torch.topk(prob, k=top_k)
        top3 = [{'label': names[i], 'prob': round(p * 100, 2)}
                for p, i in zip(top_prob.tolist(), top_idx.tolist())]

    return names[pred_idx.item()], round(confidence.item() * 100, 2), top3


def decode_image(payload):
    """把前端传来的 dataURL 或 base64 字符串解码成 PIL 图片"""
    if not payload:
        raise ValueError('未收到图片数据')

    if isinstance(payload, str) and payload.startswith('data:'):
        payload = payload.split(',', 1)[1]
    raw = base64.b64decode(payload)
    if len(raw) < 64:
        raise ValueError('图片数据不完整')
    return Image.open(io.BytesIO(raw)).convert('RGB')


def evaluate_accuracy():
    """在测试集上评估教师 / 学生 / 集成准确率（结果缓存，避免重复计算）"""
    with ACCURACY_LOCK:
        if ACCURACY_CACHE:
            return ACCURACY_CACHE

        if not (TEACHER_MODEL is not None and STUDENT_MODEL is not None):
            raise RuntimeError('教师或学生模型未加载')
        if not os.path.isdir(TEST_DIR):
            raise RuntimeError(f'未找到测试集目录：{TEST_DIR}')

        dataset = datasets.ImageFolder(root=TEST_DIR,
                                       transform=TRANSFORM)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        correct_t = correct_s = correct_e = total = 0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                t_logits = TEACHER_MODEL(images)
                s_logits = STUDENT_MODEL(images)
                e_logits = (t_logits + s_logits) / 2.0

                _, t_pred = torch.max(t_logits, 1)
                _, s_pred = torch.max(s_logits, 1)
                _, e_pred = torch.max(e_logits, 1)

                correct_t += (t_pred == labels).sum().item()
                correct_s += (s_pred == labels).sum().item()
                correct_e += (e_pred == labels).sum().item()
                total += labels.size(0)

        ACCURACY_CACHE.update({
            'total': total,
            'teacher': round(correct_t / total * 100, 2),
            'student': round(correct_s / total * 100, 2),
            'ensemble': round(correct_e / total * 100, 2),
        })

        if TRANSFER_MODEL is not None:
            transfer_set = datasets.ImageFolder(root=TEST_DIR, transform=TRANSFER_TRANSFORM)
            transfer_loader = DataLoader(transfer_set, batch_size=BATCH_SIZE,
                                         shuffle=False, num_workers=0)
            correct_transfer = 0
            with torch.no_grad():
                for images, labels in transfer_loader:
                    images, labels = images.to(DEVICE), labels.to(DEVICE)
                    _, preds = torch.max(TRANSFER_MODEL(images), 1)
                    correct_transfer += (preds == labels).sum().item()
            ACCURACY_CACHE['transfer'] = round(correct_transfer / total * 100, 2)

        if ALEXNET_MODEL is not None:
            alex_set = datasets.ImageFolder(root=TEST_DIR, transform=ALEXNET_TRANSFORM)
            alex_loader = DataLoader(alex_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
            correct_alex = 0
            with torch.no_grad():
                for images, labels in alex_loader:
                    images, labels = images.to(DEVICE), labels.to(DEVICE)
                    _, preds = torch.max(ALEXNET_MODEL(images), 1)
                    correct_alex += (preds == labels).sum().item()
            ACCURACY_CACHE['alexnet'] = round(correct_alex / total * 100, 2)

        if VGG_MODEL is not None:
            vgg_set = datasets.ImageFolder(root=TEST_DIR, transform=VGG_TRANSFORM)
            vgg_loader = DataLoader(vgg_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
            correct_vgg = 0
            with torch.no_grad():
                for images, labels in vgg_loader:
                    images, labels = images.to(DEVICE), labels.to(DEVICE)
                    _, preds = torch.max(VGG_MODEL(images), 1)
                    correct_vgg += (preds == labels).sum().item()
            ACCURACY_CACHE['vgg'] = round(correct_vgg / total * 100, 2)

        return ACCURACY_CACHE


def verify_login(username, password):
    """校验账号，成功返回 (uid, role)，失败返回 None

    先查数据库（含注册用户），再兼容 user_info.txt 里的旧明文账号。
    """
    with closing(get_db()) as conn:
        row = conn.execute('SELECT id, password_hash, role FROM users WHERE username=?',
                           (username,)).fetchone()
    if row:
        if check_password_hash(row['password_hash'], password):
            return row['id'], (row['role'] or 'user')
        return None
    legacy = {name.lower(): pwd for name, pwd in USERS.items()}
    if legacy.get(username) == password:
        return 0, ('admin' if username.lower() == 'admin' else 'user')
    return None


@app.route('/login', methods=['GET', 'POST'])
def login_page():
    error = None
    role = (request.values.get('role') or 'user').strip()
    if role not in ('user', 'admin'):
        role = 'user'

    if request.method == 'POST':
        username = (request.form.get('username') or '').strip()
        password = (request.form.get('password') or '').strip()
        result = verify_login(username, password)
        if result is None:
            error = '用户名或密码错误'
        else:
            uid, db_role = result
            if role == 'admin' and db_role != 'admin':
                error = '该账号没有管理端权限，请切换到用户端登录'
            else:
                session.clear()
                session['user'] = username
                session['uid'] = uid
                session['role'] = db_role
                if role == 'admin':
                    return redirect(url_for('admin_dashboard'))
                return redirect(url_for('index'))
    return render_template('login.html', error=error, role=role)


@app.route('/register', methods=['GET', 'POST'])
def register_page():
    error = None
    if request.method == 'POST':
        username = (request.form.get('username') or '').strip()
        password = (request.form.get('password') or '').strip()
        confirm = (request.form.get('confirm') or '').strip()
        if len(username) < 2:
            error = '用户名至少 2 个字符'
        elif len(password) < 6:
            error = '密码至少 6 位'
        elif password != confirm:
            error = '两次输入的密码不一致'
        else:
            try:
                with closing(get_db()) as conn:
                    cur = conn.execute(
                        'INSERT INTO users (username, password_hash, nickname, role, created_at) '
                        'VALUES (?,?,?,?,?)',
                        (username, generate_password_hash(password), username, 'user',
                         now_text()))
                    conn.execute('INSERT INTO user_settings (user_id) VALUES (?)',
                                 (cur.lastrowid,))
                    conn.commit()
                    uid = cur.lastrowid
                session.clear()
                session['user'] = username
                session['uid'] = uid
                session['role'] = 'user'
                return redirect(url_for('index'))
            except sqlite3.IntegrityError:
                error = '该用户名已被注册'
    return render_template('register.html', error=error)


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login_page'))


@app.route('/')
@login_required
def index():
    uid = current_uid()
    recent = []
    with closing(get_db()) as conn:
        rows = conn.execute(
            'SELECT id, label, confidence, image, created_at FROM history '
            'WHERE user_id=? AND image IS NOT NULL ORDER BY id DESC LIMIT 3',
            (uid,)).fetchall()
    for row in rows:
        recent.append({
            'id': row['id'],
            'label': row['label'],
            'confidence': row['confidence'],
            'created_at': row['created_at'],
            'image_url': url_for('uploaded_file', filename=row['image']),
        })
    return render_template('index.html', user=session.get('user'), active='index',
                           settings=get_settings(uid), classes=CLASS_NAMES,
                           recent=recent)


@app.route('/curves')
@login_required
def curves():
    return render_template('curves.html', user=session.get('user'), active='curves')


@app.route('/wiki')
@login_required
def wiki():
    keyword = (request.args.get('q') or '').strip()
    items = []
    for name in VEGETABLE_NAMES:
        info = KNOWLEDGE.get(name, {})
        if keyword and keyword not in name and keyword not in info.get('alias', ''):
            continue
        items.append({
            'name': name,
            'alias': info.get('alias', ''),
            'season': info.get('season', ''),
            'kcal': info.get('kcal', ''),
            'recipe_count': len(RECIPES.get(name, [])),
        })
    return render_template('wiki.html', user=session.get('user'), active='wiki',
                           items=items, keyword=keyword,
                           favorites=favorite_set(current_uid()))


@app.route('/wiki/<name>')
@login_required
def wiki_detail(name):
    info = KNOWLEDGE.get(name)
    if not info:
        return redirect(url_for('wiki'))
    return render_template('wiki_detail.html', user=session.get('user'), active='wiki',
                           name=name, info=info, recipes=RECIPES.get(name, []),
                           favorite=name in favorite_set(current_uid()))


@app.route('/recipes')
@login_required
def recipes():
    veg = (request.args.get('veg') or '').strip()
    items = []
    for name in VEGETABLE_NAMES:
        if veg and veg != name:
            continue
        for index, recipe in enumerate(RECIPES.get(name, [])):
            items.append({**recipe, 'vegetable': name, 'index': index})
    return render_template('recipes.html', user=session.get('user'), active='recipes',
                           items=items, veg=veg, vegetables=VEGETABLE_NAMES)


@app.route('/recipes/<veg>/<int:index>')
@login_required
def recipe_detail(veg, index):
    menu = RECIPES.get(veg) or []
    if not (0 <= index < len(menu)):
        return redirect(url_for('recipes'))
    return render_template('recipe_detail.html', user=session.get('user'), active='recipes',
                           recipe=menu[index], vegetable=veg, index=index,
                           info=KNOWLEDGE.get(veg, {}),
                           favorite=veg in favorite_set(current_uid()))


@app.route('/history')
@login_required
def history():
    uid = current_uid()
    veg = (request.args.get('veg') or '').strip()
    keyword = (request.args.get('q') or '').strip()

    sql = 'SELECT * FROM history WHERE user_id=?'
    params = [uid]
    if veg:
        sql += ' AND label=?'
        params.append(veg)
    if keyword:
        sql += ' AND (label LIKE ? OR mode LIKE ? OR created_at LIKE ?)'
        params.extend([f'%{keyword}%'] * 3)
    sql += ' ORDER BY id DESC LIMIT 200'

    with closing(get_db()) as conn:
        rows = conn.execute(sql, params).fetchall()
        # 筛选项来自该用户全部记录，切换筛选时按钮不会消失
        label_rows = conn.execute(
            'SELECT label, COUNT(*) AS c FROM history WHERE user_id=? '
            'GROUP BY label ORDER BY c DESC, label', (uid,)).fetchall()
        total_count = conn.execute('SELECT COUNT(*) AS c FROM history WHERE user_id=?',
                                   (uid,)).fetchone()['c']

    records = []
    for row in rows:
        records.append({
            'id': row['id'],
            'label': row['label'],
            'confidence': row['confidence'],
            'mode': row['mode'],
            'created_at': row['created_at'],
            'image_url': url_for('uploaded_file', filename=row['image']) if row['image'] else None,
            'has_wiki': row['label'] in KNOWLEDGE,
            'has_recipe': bool(RECIPES.get(row['label'])),
        })

    favs = favorite_set(uid)
    favorite_items = []
    for name in VEGETABLE_NAMES:
        if name in favs:
            info = KNOWLEDGE.get(name, {})
            favorite_items.append({'name': name, 'alias': info.get('alias', ''),
                                   'kcal': info.get('kcal', ''),
                                   'recipe_count': len(RECIPES.get(name, []))})
    return render_template('history.html', user=session.get('user'), active='history',
                           records=records, favorite_items=favorite_items,
                           labels=[{'name': r['label'], 'count': r['c']} for r in label_rows],
                           veg=veg, keyword=keyword, total_count=total_count)


@app.route('/uploads/<path:filename>')
@login_required
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    uid = current_uid()
    message = error = None

    if request.method == 'POST':
        action = request.form.get('action')
        if action == 'profile':
            nickname = (request.form.get('nickname') or '').strip()[:20]
            with closing(get_db()) as conn:
                conn.execute('UPDATE users SET nickname=? WHERE id=?', (nickname, uid))
                conn.commit()
            message = '昵称已更新'
        elif action == 'password':
            old = request.form.get('old_password') or ''
            new = request.form.get('new_password') or ''
            confirm = request.form.get('confirm_password') or ''
            with closing(get_db()) as conn:
                row = conn.execute('SELECT password_hash FROM users WHERE id=?', (uid,)).fetchone()
            if row is None or not check_password_hash(row['password_hash'], old):
                error = '原密码不正确'
            elif len(new) < 6:
                error = '新密码至少 6 位'
            elif new != confirm:
                error = '两次输入的新密码不一致'
            else:
                with closing(get_db()) as conn:
                    conn.execute('UPDATE users SET password_hash=? WHERE id=?',
                                 (generate_password_hash(new), uid))
                    conn.commit()
                message = '密码已修改'
        elif action == 'avatar':
            file = request.files.get('avatar')
            if file is None or not file.filename:
                error = '请选择要上传的头像图片'
            else:
                ext = os.path.splitext(file.filename)[1].lower()
                if ext not in ('.jpg', '.jpeg', '.png', '.webp', '.bmp'):
                    error = '头像仅支持 JPG / PNG / WEBP / BMP 格式'
                else:
                    filename = f"avatar_{uid}_{uuid.uuid4().hex[:8]}{ext}"
                    file.save(os.path.join(AVATAR_DIR, filename))
                    with closing(get_db()) as conn:
                        old = conn.execute('SELECT avatar FROM users WHERE id=?',
                                           (uid,)).fetchone()['avatar']
                        conn.execute('UPDATE users SET avatar=? WHERE id=?', (filename, uid))
                        conn.commit()
                    if old:
                        try:
                            os.remove(os.path.join(AVATAR_DIR, old))
                        except OSError:
                            pass
                    message = '头像已更新'
        elif action == 'settings':
            auto_save = 1 if request.form.get('auto_save') else 0
            mode = request.form.get('default_mode') or 'transfer'
            if mode not in ('teacher', 'student', 'ensemble', 'transfer', 'alexnet', 'vgg'):
                mode = 'transfer'
            with closing(get_db()) as conn:
                conn.execute(
                    'INSERT INTO user_settings (user_id, auto_save, default_mode) VALUES (?,?,?) '
                    'ON CONFLICT(user_id) DO UPDATE SET auto_save=excluded.auto_save, '
                    'default_mode=excluded.default_mode',
                    (uid, auto_save, mode))
                conn.commit()
            message = '设置已保存'

    with closing(get_db()) as conn:
        user_row = conn.execute(
            'SELECT username, nickname, avatar, created_at FROM users WHERE id=?',
            (uid,)).fetchone()
        history_count = conn.execute('SELECT COUNT(*) AS c FROM history WHERE user_id=?',
                                     (uid,)).fetchone()['c']
        favorite_count = conn.execute('SELECT COUNT(*) AS c FROM favorites WHERE user_id=?',
                                      (uid,)).fetchone()['c']
        feedback_rows = conn.execute(
            'SELECT content, created_at FROM feedback WHERE user_id=? '
            'ORDER BY id DESC LIMIT 20', (uid,)).fetchall()

    avatar_url = (url_for('avatar_file', filename=user_row['avatar'])
                  if user_row and user_row['avatar'] else None)
    return render_template('profile.html', user=session.get('user'), active='profile',
                           info=dict(user_row) if user_row else {'username': session.get('user'),
                                                                 'nickname': '', 'avatar': None,
                                                                 'created_at': ''},
                           avatar_url=avatar_url,
                           feedbacks=[dict(r) for r in feedback_rows],
                           settings=get_settings(uid), history_count=history_count,
                           favorite_count=favorite_count, message=message, error=error)


@app.route('/avatars/<path:filename>')
@login_required
def avatar_file(filename):
    return send_from_directory(AVATAR_DIR, filename)


# ---------- 管理端 ----------
@app.route('/admin')
@admin_required
def admin_dashboard():
    with closing(get_db()) as conn:
        user_count = conn.execute(
            "SELECT COUNT(*) AS c FROM users WHERE role='user'").fetchone()['c']
        history_count = conn.execute('SELECT COUNT(*) AS c FROM history').fetchone()['c']
        favorite_count = conn.execute('SELECT COUNT(*) AS c FROM favorites').fetchone()['c']
        feedback_count = conn.execute('SELECT COUNT(*) AS c FROM feedback').fetchone()['c']
        feedbacks = conn.execute(
            'SELECT f.content, f.created_at, u.username FROM feedback f '
            'LEFT JOIN users u ON u.id=f.user_id ORDER BY f.id DESC LIMIT 5').fetchall()
        recent = conn.execute(
            'SELECT h.label, h.confidence, h.created_at, u.username FROM history h '
            'LEFT JOIN users u ON u.id=h.user_id ORDER BY h.id DESC LIMIT 5').fetchall()

    return render_template('admin_dashboard.html', user=session.get('user'), active='admin',
                           slots=[slot_info(s) for s in MODEL_SLOTS],
                           stats={'users': user_count, 'history': history_count,
                                  'favorites': favorite_count, 'feedback': feedback_count},
                           feedbacks=[dict(r) for r in feedbacks],
                           recent=[dict(r) for r in recent])


@app.route('/admin/models')
@admin_required
def admin_models():
    return render_template('admin_models.html', user=session.get('user'), active='models',
                           slots=[slot_info(s) for s in MODEL_SLOTS],
                           classes=CLASS_NAMES, ensemble=ENSEMBLE_OK,
                           message=(request.args.get('msg') or '').strip() or None,
                           error=(request.args.get('err') or '').strip() or None)


@app.route('/admin/models/reload', methods=['POST'])
@admin_required
def admin_model_reload():
    slot = request.form.get('slot')
    if slot not in MODEL_SLOTS:
        return redirect(url_for('admin_models', err='未知的模型槽位'))
    ok = reload_slot(slot)
    logger.info('管理端重新加载模型：%s → %s', slot, '成功' if ok else '失败')
    if ok:
        return redirect(url_for('admin_models', msg=f'{MODEL_SLOTS[slot]["title"]} 已重新加载'))
    return redirect(url_for('admin_models', err=f'{MODEL_SLOTS[slot]["title"]} 加载失败，请检查模型文件'))


@app.route('/admin/models/upload', methods=['POST'])
@admin_required
def admin_model_upload():
    slot = request.form.get('slot')
    file = request.files.get('model')
    if slot not in MODEL_SLOTS:
        return redirect(url_for('admin_models', err='未知的模型槽位'))
    if file is None or not file.filename:
        return redirect(url_for('admin_models', err='请选择要上传的模型文件'))
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ('.pth', '.pt'):
        return redirect(url_for('admin_models', err='仅支持 .pth / .pt 模型文件'))

    target = os.path.join(MODEL_DIR, MODEL_SLOTS[slot]['file'])
    backup = target + '.bak'
    if os.path.exists(target):
        os.replace(target, backup)      # 原模型留一份备份，加载失败可回滚
    file.save(target)
    ok = reload_slot(slot)
    logger.info('管理端上传模型：%s（%s）→ %s', slot, file.filename, '加载成功' if ok else '加载失败')
    if ok:
        return redirect(url_for('admin_models', msg=f'{MODEL_SLOTS[slot]["title"]} 已更新并立即生效'))
    if os.path.exists(backup):
        os.replace(backup, target)
        reload_slot(slot)
        return redirect(url_for('admin_models', err='新模型加载失败，已自动回滚到原模型'))
    return redirect(url_for('admin_models', err='模型加载失败，请检查文件格式'))


# ---------- 管理端：菜谱管理（上传菜名自动生成） ----------
@app.route('/admin/recipes')
@admin_required
def admin_recipes():
    items = []
    for veg in VEGETABLE_NAMES:
        for index, recipe in enumerate(RECIPES.get(veg, [])):
            items.append({'vegetable': veg, 'index': index, **recipe})
    summary = [{'name': veg, 'count': len(RECIPES.get(veg, []))} for veg in VEGETABLE_NAMES]
    return render_template('admin_recipes.html', user=session.get('user'), active='recipes',
                           items=items, summary=summary, total=len(items),
                           vegetables=VEGETABLE_NAMES,
                           message=(request.args.get('msg') or '').strip() or None,
                           error=(request.args.get('err') or '').strip() or None)


@app.route('/admin/recipes/upload', methods=['POST'])
@admin_required
def admin_recipe_upload():
    """上传菜名（文本框或 txt/csv/md 文件），自动生成完整菜谱并写入菜谱库"""
    choice = (request.form.get('vegetable') or '').strip()
    text = request.form.get('names') or ''

    file = request.files.get('file')
    if file is not None and file.filename:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in ('.txt', '.csv', '.md'):
            return redirect(url_for('admin_recipes', err='菜名文件仅支持 .txt / .csv / .md'))
        raw = file.read()
        if len(raw) > 200 * 1024:
            return redirect(url_for('admin_recipes', err='文件过大（上限 200KB）'))
        decoded = None
        for encoding in ('utf-8-sig', 'gbk'):
            try:
                decoded = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if decoded is None:
            return redirect(url_for('admin_recipes', err='文件编码无法识别，请另存为 UTF-8'))
        text = decoded + '\n' + text

    names = parse_recipe_names(text)
    if not names:
        return redirect(url_for('admin_recipes', err='请填写或上传菜名（每行一个）'))
    if len(names) > 20:
        return redirect(url_for('admin_recipes', err='单次最多上传 20 个菜名'))

    created, skipped = [], []
    with RECIPE_LOCK:
        for name in names:
            veg = choice if choice in VEGETABLE_NAMES else detect_vegetable(name)
            if not veg:
                skipped.append(f'{name}（无法判断所属蔬菜）')
                continue
            if any(r.get('name') == name for r in RECIPES.get(veg, [])):
                skipped.append(f'{name}（已存在）')
                continue
            RECIPES.setdefault(veg, []).append(build_recipe(name, veg))
            created.append(f'{veg}·{name}')
        if created:
            save_recipes()
    logger.info('管理端自动生成菜谱：%d 条', len(created))

    if not created:
        return redirect(url_for('admin_recipes',
                                err='没有新增菜谱：' + '、'.join(skipped[:6])))
    msg = f'已自动生成 {len(created)} 条菜谱：' + '、'.join(created[:8])
    if len(created) > 8:
        msg += f' 等 {len(created)} 条'
    if skipped:
        msg += '；跳过：' + '、'.join(skipped[:5])
    return redirect(url_for('admin_recipes', msg=msg))


@app.route('/admin/recipes/delete', methods=['POST'])
@admin_required
def admin_recipe_delete():
    veg = (request.form.get('vegetable') or '').strip()
    try:
        index = int(request.form.get('index') or -1)
    except ValueError:
        index = -1
    menu = RECIPES.get(veg) or []
    if not (0 <= index < len(menu)):
        return redirect(url_for('admin_recipes', err='菜谱不存在或已被删除'))
    with RECIPE_LOCK:
        removed = menu.pop(index)
        save_recipes()
    logger.info('管理端删除菜谱：%s·%s', veg, removed.get('name'))
    return redirect(url_for('admin_recipes', msg=f'已删除菜谱：{removed.get("name")}'))


# ---------- 管理端：蔬菜百科管理（编辑百科内容） ----------
WIKI_TEXT_FIELDS = [
    ('alias', '别名', '如：西红柿、洋柿子'),
    ('season', '上市季节', '如：夏秋为主，全年可购'),
    ('origin', '产地', '如：原产南美洲，新疆、山东为主产区'),
    ('kcal', '热量', '如：约 20 kcal / 100 g'),
]
WIKI_LIST_FIELDS = [
    ('nutrition', '营养成分', '每行一条'),
    ('benefits', '食用功效', '每行一条'),
    ('taboo', '禁忌人群', '每行一条'),
    ('storage', '储存方法', '每行一条'),
    ('tips', '挑选技巧', '每行一条'),
]


@app.route('/admin/wiki')
@admin_required
def admin_wiki():
    items = []
    for name in VEGETABLE_NAMES:
        info = KNOWLEDGE.get(name, {})
        items.append({
            'name': name,
            'alias': info.get('alias', ''),
            'season': info.get('season', ''),
            'kcal': info.get('kcal', ''),
            'item_count': sum(len(info.get(f, []) or []) for f, _, _ in WIKI_LIST_FIELDS),
        })
    return render_template('admin_wiki.html', user=session.get('user'), active='wiki',
                           items=items,
                           message=(request.args.get('msg') or '').strip() or None,
                           error=(request.args.get('err') or '').strip() or None)


@app.route('/admin/wiki/<name>', methods=['GET', 'POST'])
@admin_required
def admin_wiki_edit(name):
    if name not in KNOWLEDGE:
        return redirect(url_for('admin_wiki', err='未知蔬菜'))

    if request.method == 'POST':
        new_info = {field: (request.form.get(field) or '').strip()
                    for field, _, _ in WIKI_TEXT_FIELDS}
        for field, _, _ in WIKI_LIST_FIELDS:
            raw = (request.form.get(field) or '').replace('\r\n', '\n')
            new_info[field] = [line.strip() for line in raw.split('\n') if line.strip()]
        with KNOWLEDGE_LOCK:
            KNOWLEDGE[name] = new_info
            save_knowledge()
        logger.info('管理端修改百科：%s', name)
        return redirect(url_for('admin_wiki_edit', name=name, msg=f'{name} 的百科内容已保存'))

    info = KNOWLEDGE.get(name, {})
    return render_template('admin_wiki_edit.html', user=session.get('user'), active='wiki',
                           name=name, info=info,
                           text_fields=WIKI_TEXT_FIELDS, list_fields=WIKI_LIST_FIELDS,
                           message=(request.args.get('msg') or '').strip() or None,
                           error=(request.args.get('err') or '').strip() or None)


# ---------- 管理端：用户管理（重置密码 / 角色调整 / 删除用户） ----------
@app.route('/admin/users')
@admin_required
def admin_users():
    with closing(get_db()) as conn:
        rows = conn.execute(
            'SELECT u.id, u.username, u.nickname, u.role, u.created_at, '
            '  (SELECT COUNT(*) FROM history h WHERE h.user_id=u.id) AS history_count, '
            '  (SELECT COUNT(*) FROM favorites f WHERE f.user_id=u.id) AS favorite_count '
            'FROM users u ORDER BY u.id').fetchall()
    return render_template('admin_users.html', user=session.get('user'), active='users',
                           users=[dict(r) for r in rows], my_uid=current_uid(),
                           message=(request.args.get('msg') or '').strip() or None,
                           error=(request.args.get('err') or '').strip() or None)


@app.route('/admin/users/reset-password', methods=['POST'])
@admin_required
def admin_user_reset_password():
    try:
        uid = int(request.form.get('uid') or -1)
    except ValueError:
        uid = -1
    new_password = (request.form.get('new_password') or '').strip()
    if len(new_password) < 6:
        return redirect(url_for('admin_users', err='新密码至少 6 位'))
    with closing(get_db()) as conn:
        row = conn.execute('SELECT username FROM users WHERE id=?', (uid,)).fetchone()
        if row is None:
            return redirect(url_for('admin_users', err='用户不存在'))
        conn.execute('UPDATE users SET password_hash=? WHERE id=?',
                     (generate_password_hash(new_password), uid))
        conn.commit()
    logger.info('管理端重置用户密码：%s', row['username'])
    return redirect(url_for('admin_users', msg=f'已重置用户 {row["username"]} 的密码'))


@app.route('/admin/users/role', methods=['POST'])
@admin_required
def admin_user_role():
    try:
        uid = int(request.form.get('uid') or -1)
    except ValueError:
        uid = -1
    role = 'admin' if (request.form.get('role') or '') == 'admin' else 'user'
    with closing(get_db()) as conn:
        row = conn.execute('SELECT username, role FROM users WHERE id=?', (uid,)).fetchone()
        if row is None:
            return redirect(url_for('admin_users', err='用户不存在'))
        if row['username'].lower() == 'admin':
            return redirect(url_for('admin_users', err='内置 admin 账号的角色不可更改'))
        if uid == current_uid():
            return redirect(url_for('admin_users', err='不能修改当前登录账号的角色'))
        conn.execute('UPDATE users SET role=? WHERE id=?', (role, uid))
        conn.commit()
    logger.info('管理端调整用户角色：%s → %s', row['username'], role)
    label = '管理员' if role == 'admin' else '普通用户'
    return redirect(url_for('admin_users', msg=f'已将用户 {row["username"]} 设为{label}'))


@app.route('/admin/users/delete', methods=['POST'])
@admin_required
def admin_user_delete():
    try:
        uid = int(request.form.get('uid') or -1)
    except ValueError:
        uid = -1
    with closing(get_db()) as conn:
        row = conn.execute('SELECT username, avatar FROM users WHERE id=?', (uid,)).fetchone()
        if row is None:
            return redirect(url_for('admin_users', err='用户不存在'))
        if row['username'].lower() == 'admin':
            return redirect(url_for('admin_users', err='内置 admin 账号不可删除'))
        if uid == current_uid():
            return redirect(url_for('admin_users', err='不能删除当前登录的账号'))
        images = [r['image'] for r in conn.execute(
            'SELECT image FROM history WHERE user_id=?', (uid,)).fetchall() if r['image']]
        conn.execute('DELETE FROM history WHERE user_id=?', (uid,))
        conn.execute('DELETE FROM favorites WHERE user_id=?', (uid,))
        conn.execute('DELETE FROM user_settings WHERE user_id=?', (uid,))
        conn.execute('DELETE FROM feedback WHERE user_id=?', (uid,))
        conn.execute('DELETE FROM users WHERE id=?', (uid,))
        conn.commit()
    for name in images:
        try:
            os.remove(os.path.join(UPLOAD_DIR, name))
        except OSError:
            pass
    if row['avatar']:
        try:
            os.remove(os.path.join(AVATAR_DIR, row['avatar']))
        except OSError:
            pass
    logger.info('管理端删除用户：%s（连同 %d 条识别记录）', row['username'], len(images))
    return redirect(url_for('admin_users', msg=f'已删除用户 {row["username"]} 及其 {len(images)} 条识别记录'))


@app.route('/api/history/<int:hid>/delete', methods=['POST'])
@login_required
def api_history_delete(hid):
    uid = current_uid()
    with closing(get_db()) as conn:
        row = conn.execute('SELECT image FROM history WHERE id=? AND user_id=?',
                           (hid, uid)).fetchone()
        if row is None:
            return jsonify({'ok': False, 'error': '记录不存在'}), 404
        conn.execute('DELETE FROM history WHERE id=?', (hid,))
        conn.commit()
    if row['image']:
        try:
            os.remove(os.path.join(UPLOAD_DIR, row['image']))
        except OSError:
            pass
    return jsonify({'ok': True})


@app.route('/api/favorite', methods=['POST'])
@login_required
def api_favorite():
    """收藏/取消收藏某种蔬菜（同一种蔬菜对同一用户只存一条）"""
    uid = current_uid()
    data = request.get_json(silent=True) or {}
    veg = (data.get('vegetable') or '').strip()
    if veg not in KNOWLEDGE:
        return jsonify({'ok': False, 'error': '未知蔬菜'}), 400

    with closing(get_db()) as conn:
        exists = conn.execute('SELECT 1 FROM favorites WHERE user_id=? AND vegetable=?',
                              (uid, veg)).fetchone()
        if exists:
            conn.execute('DELETE FROM favorites WHERE user_id=? AND vegetable=?', (uid, veg))
            active = False
        else:
            conn.execute('INSERT INTO favorites (user_id, vegetable, created_at) VALUES (?,?,?)',
                         (uid, veg, now_text()))
            active = True
        conn.commit()
    return jsonify({'ok': True, 'active': active})


@app.route('/api/feedback', methods=['POST'])
@login_required
def api_feedback():
    uid = current_uid()
    data = request.get_json(silent=True) or {}
    content = (data.get('content') or '').strip()
    if len(content) < 5:
        return jsonify({'ok': False, 'error': '反馈内容太短（至少 5 个字）'}), 400
    with closing(get_db()) as conn:
        conn.execute('INSERT INTO feedback (user_id, content, created_at) VALUES (?,?,?)',
                     (uid, content[:500], now_text()))
        conn.commit()
    return jsonify({'ok': True})


@app.route('/api/status')
@login_required
def api_status():
    return jsonify({
        'classes': CLASS_NAMES,
        'device': str(DEVICE),
        'teacher': {'loaded': TEACHER_MODEL is not None, **TEACHER_META},
        'student': {'loaded': STUDENT_MODEL is not None, **STUDENT_META},
        'transfer': {'loaded': TRANSFER_MODEL is not None, **TRANSFER_META},
        'alexnet': {'loaded': ALEXNET_MODEL is not None, **ALEXNET_META},
        'vgg': {'loaded': VGG_MODEL is not None, **VGG_META},
        'ensemble': ENSEMBLE_OK,
    })


@app.route('/healthz')
def healthz():
    """健康检查：服务活着就返回 200，便于外部监控/自检"""
    return jsonify({
        'ok': True,
        'teacher': TEACHER_MODEL is not None,
        'student': STUDENT_MODEL is not None,
        'transfer': TRANSFER_MODEL is not None,
        'alexnet': ALEXNET_MODEL is not None,
        'vgg': VGG_MODEL is not None,
        'ensemble': ENSEMBLE_OK,
        'device': str(DEVICE),
    })


@app.route('/api/predict', methods=['POST'])
@login_required
def api_predict():
    data = request.get_json(silent=True) or {}
    mode = data.get('mode', 'fused')
    if mode not in ('teacher', 'student', 'ensemble', 'transfer', 'alexnet', 'vgg', 'fused'):
        mode = 'fused'

    # fused 需要全部 5 个模型；缺任何一个时降级
    if mode == 'fused':
        if None in (TRANSFER_MODEL, ALEXNET_MODEL, VGG_MODEL, TEACHER_MODEL, STUDENT_MODEL) \
                or (TRANSFER_CLASSES != CLASS_NAMES or ALEXNET_CLASSES != CLASS_NAMES
                    or VGG_CLASSES != CLASS_NAMES):
            mode = 'transfer'  # 降级到最强单模
    elif mode == 'ensemble' and not ENSEMBLE_OK:
        mode = 'teacher' if TEACHER_MODEL is not None else 'student'

    start = time.time()
    try:
        image = decode_image(data.get('image'))
        label, confidence, top3 = predict(image, mode)
    except Exception as e:
        logger.warning('预测失败（mode=%s）：%s', mode, e)
        return jsonify({'ok': False, 'error': str(e)}), 400

    elapsed = round((time.time() - start) * 1000, 1)
    logger.info('预测 %s %.2f%% | mode=%s | %.1fms', label, confidence, mode, elapsed)

    # 自动保存识别记录（可在个人中心关闭）
    uid = current_uid()
    history_id = None
    if uid and get_settings(uid)['auto_save']:
        try:
            history_id = save_history(uid, image, label, confidence, mode)
        except Exception as e:
            logger.warning('保存识别记录失败：%s', e)

    return jsonify({
        'ok': True,
        'label': label,
        'confidence': confidence,
        'top3': top3,
        'similar': similar_items(top3),
        'mode': mode,
        'elapsed': elapsed,
        'history_id': history_id,
        'has_wiki': label in KNOWLEDGE,
        'has_recipe': bool(RECIPES.get(label)),
    })


@app.route('/api/accuracy')
@login_required
def api_accuracy():
    try:
        return jsonify({'ok': True, **evaluate_accuracy()})
    except Exception as e:
        logger.warning('准确率评估失败：%s', e)
        return jsonify({'ok': False, 'error': str(e)}), 400


@app.errorhandler(HTTPException)
def handle_http_error(error):
    """404/405 等：接口返回 JSON，页面则回到首页或登录页，不暴露堆栈"""
    if request.path.startswith('/api/'):
        message = '接口不存在' if error.code == 404 else error.description
        return jsonify({'ok': False, 'error': message}), error.code
    if error.code == 404:
        return redirect(url_for('index') if session.get('user') else url_for('login_page'))
    return error


@app.errorhandler(Exception)
def handle_unexpected_error(error):
    """兜底：任何未捕获异常都记录日志并返回友好提示，服务不退出"""
    logger.exception('未捕获异常：%s %s', request.method, request.path)
    if request.path.startswith('/api/'):
        return jsonify({'ok': False, 'error': '服务器内部错误，请稍后重试'}), 500
    return '服务器内部错误，请稍后重试', 500


def is_port_busy(host, port):
    """先试连：能连上说明已有服务在监听（Windows 下 SO_REUSEADDR 会让 bind 误判为可用）"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        try:
            sock.connect((host, port))
            return True
        except OSError:
            return False


def pick_port(preferred, host='127.0.0.1', tries=20):
    """端口被占用时自动顺延，避免启动失败"""
    for port in range(preferred, preferred + tries):
        if is_port_busy(host, port):
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError(f'{preferred} 起连续 {tries} 个端口都被占用，无法启动')


def main():
    parser = argparse.ArgumentParser(description='蔬菜图像分类系统 Web 服务')
    parser.add_argument('--host', default=os.environ.get('WEB_HOST', '127.0.0.1'))
    parser.add_argument('--port', type=int, default=int(os.environ.get('WEB_PORT', 5000)))
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()

    if TEACHER_MODEL is None:
        logger.warning('教师模型未加载，页面仍可打开但预测会失败')
    if not ENSEMBLE_OK:
        logger.warning('集成模式不可用（模型缺失或类别顺序不一致）')

    port = pick_port(args.port, args.host)
    url = f'http://{args.host}:{port}'
    logger.info('设备：%s | 类别：%s | 集成可用：%s', DEVICE, CLASS_NAMES, ENSEMBLE_OK)
    logger.info('服务已启动：%s', url)

    if serve is not None:
        logger.info('运行模式：waitress（%d 线程）', args.threads)
        serve(app, host=args.host, port=port, threads=args.threads,
              channel_timeout=120, clear_untrusted_proxy_headers=True)
    else:
        logger.warning('未安装 waitress，使用 Flask 内置服务器（仅建议调试用）')
        app.run(host=args.host, port=port, debug=False, threaded=True)


if __name__ == '__main__':
    main()
