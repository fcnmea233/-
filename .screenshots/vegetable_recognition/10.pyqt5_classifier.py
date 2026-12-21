# -*- coding: utf-8 -*-
"""
10.pyqt5_classifier.py —— 蔬菜图像分类系统 · PyQt5 桌面版

支持 5 种推理模式：
    教师 CNN / 学生蒸馏 / 集成 / 迁移学习 ResNet18 / 迁移学习 AlexNet

运行：.\\venv\\Scripts\\python.exe 10.pyqt5_classifier.py
账号来自 user_info.txt（默认 admin / 123456）
"""

import os
import re
import sys

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QPixmap
from PyQt5.QtWidgets import (QApplication, QComboBox, QDialog, QFileDialog,
                             QFrame, QGridLayout, QGroupBox, QHBoxLayout,
                             QLabel, QLineEdit, QMessageBox, QProgressBar,
                             QPushButton, QVBoxLayout, QWidget)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
TEST_DIR = os.path.join(BASE_DIR, 'vegetable_images_split', 'test')
USER_INFO_PATH = os.path.join(BASE_DIR, 'user_info.txt')

PATHS = {
    'teacher': os.path.join(MODEL_DIR, 'vegetable_classification_model.pth'),
    'student': os.path.join(MODEL_DIR, 'distilled_vegetable_model.pth'),
    'transfer': os.path.join(MODEL_DIR, 'transfer_resnet_model.pth'),
    'alexnet': os.path.join(MODEL_DIR, 'transfer_alexnet_model.pth'),
}

MODE_LABELS = [
    ('teacher', '教师 CNN'),
    ('student', '学生蒸馏'),
    ('ensemble', '集成模型'),
    ('transfer', '迁移学习 ResNet18'),
    ('alexnet', '迁移学习 AlexNet'),
]

DEFAULT_CLASS_NAMES = ["土豆", "手机", "番茄", "胡萝卜", "茄子", "西兰花", "青椒", "黄瓜"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CNN_IMG_SIZE = 128
BATCH_SIZE = 16

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def tta_prob(model, tensor):
    """TTA（测试时增强）：原图 + 水平翻转的概率平均，让置信度更稳更高"""
    prob = torch.softmax(model(tensor), dim=1)
    prob_flip = torch.softmax(model(torch.flip(tensor, dims=[3])), dim=1)
    return (prob + prob_flip) / 2.0


class VegetableCNN(nn.Module):
    """与 3.train_cnn.py 结构保持一致"""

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


def build_transform(img_size):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


class ModelZoo:
    """统一加载 4 个权重文件，提供预测与测试集评估"""

    def __init__(self):
        self.cnn_transform = build_transform(CNN_IMG_SIZE)
        self.models = {}
        self.classes = {}
        self.transforms = {}
        self.meta = {}

        for key in ('teacher', 'student'):
            self._load_cnn(key, PATHS[key])
        for key in ('transfer', 'alexnet'):
            self._load_transfer(key, PATHS[key])

        # 集成要求教师与学生模型类别顺序一致
        self.ensemble_ok = (self.models.get('teacher') is not None
                            and self.models.get('student') is not None
                            and self.classes.get('teacher') == self.classes.get('student'))

    def _load_cnn(self, key, path):
        if not os.path.exists(path):
            return
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
        names = checkpoint.get('class_names') or DEFAULT_CLASS_NAMES
        net = VegetableCNN(num_classes=len(names))
        net.load_state_dict(checkpoint['model_state_dict'])
        net.to(DEVICE).eval()
        self.models[key] = net
        self.classes[key] = names
        self.transforms[key] = self.cnn_transform
        self.meta[key] = {
            'accuracy': checkpoint.get('final_accuracy', checkpoint.get('best_test_acc')),
            'arch': 'VegetableCNN',
        }

    def _load_transfer(self, key, path):
        if not os.path.exists(path):
            return
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
        names = checkpoint.get('class_names') or DEFAULT_CLASS_NAMES
        img_size = checkpoint.get('img_size', 160)
        arch = checkpoint.get('arch', 'resnet18')

        if arch == 'alexnet':
            net = models.alexnet(weights=None)
            net.classifier[6] = nn.Linear(net.classifier[6].in_features, len(names))
        else:
            net = models.resnet18(weights=None)
            net.fc = nn.Linear(net.fc.in_features, len(names))

        net.load_state_dict(checkpoint['model_state_dict'])
        net.to(DEVICE).eval()
        self.models[key] = net
        self.classes[key] = names
        self.transforms[key] = build_transform(img_size)
        self.meta[key] = {
            'accuracy': checkpoint.get('best_test_acc', checkpoint.get('final_accuracy')),
            'arch': arch,
        }

    def predict(self, image, mode):
        """返回 (类别, 置信度%, top3列表, 耗时ms)"""
        import time
        start = time.time()
        rgb = image.convert('RGB')

        with torch.no_grad():
            if mode == 'ensemble' and self.ensemble_ok:
                tensor = self.transforms['teacher'](rgb).unsqueeze(0).to(DEVICE)
                # 两个模型各自做 TTA，再对概率取平均
                prob = (tta_prob(self.models['teacher'], tensor)
                        + tta_prob(self.models['student'], tensor)) / 2.0
                names = self.classes['teacher']
            elif mode in self.models:
                tensor = self.transforms[mode](rgb).unsqueeze(0).to(DEVICE)
                prob = tta_prob(self.models[mode], tensor)
                names = self.classes[mode]
            else:
                raise RuntimeError('该模式对应模型未加载')

            prob = prob[0]
            confidence, pred_idx = torch.max(prob, 0)
            top_prob, top_idx = torch.topk(prob, k=min(3, prob.size(0)))

        top3 = [(names[i], round(p * 100, 2)) for p, i in zip(top_prob.tolist(), top_idx.tolist())]
        return names[pred_idx.item()], round(confidence.item() * 100, 2), top3, (time.time() - start) * 1000

    def evaluate(self, mode):
        """在测试集上评估指定模式（集成模式单独算）"""
        if not os.path.isdir(TEST_DIR):
            raise RuntimeError('未找到测试集目录')
        if mode == 'ensemble':
            if not self.ensemble_ok:
                raise RuntimeError('集成模式不可用')
            tf = self.transforms['teacher']
        elif mode in self.models:
            tf = self.transforms[mode]
        else:
            raise RuntimeError('该模式对应模型未加载')

        dataset = datasets.ImageFolder(root=TEST_DIR, transform=tf)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        correct = total = 0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                if mode == 'ensemble':
                    logits = (self.models['teacher'](images) + self.models['student'](images)) / 2.0
                else:
                    logits = self.models[mode](images)
                _, preds = torch.max(logits, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        return correct / total * 100, total


class PredictWorker(QThread):
    finished_ok = pyqtSignal(str, float, list, float)
    failed = pyqtSignal(str)

    def __init__(self, zoo, image, mode):
        super().__init__()
        self.zoo = zoo
        self.image = image
        self.mode = mode

    def run(self):
        try:
            label, conf, top3, elapsed = self.zoo.predict(self.image, self.mode)
            self.finished_ok.emit(label, conf, top3, elapsed)
        except Exception as e:
            self.failed.emit(str(e))


class EvalWorker(QThread):
    finished_ok = pyqtSignal(str, float, int)
    failed = pyqtSignal(str)

    def __init__(self, zoo, mode):
        super().__init__()
        self.zoo = zoo
        self.mode = mode

    def run(self):
        try:
            acc, total = self.zoo.evaluate(self.mode)
            self.finished_ok.emit(self.mode, acc, total)
        except Exception as e:
            self.failed.emit(str(e))


STYLE = """
QWidget { background: #eef2f8; color: #13203a; font-family: "Microsoft YaHei"; font-size: 13px; }
QLabel { background: transparent; }
QGroupBox {
    background: #ffffff; border: 1px solid #e4eaf3; border-radius: 12px;
    margin-top: 14px; padding: 12px;
}
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; color: #6f7f95; }
QPushButton {
    background: #ffffff; border: 1px solid #e4eaf3; border-radius: 9px;
    padding: 8px 16px;
}
QPushButton:hover { border-color: #2f7cf6; color: #2f7cf6; }
QPushButton#primary {
    background: #2f7cf6; border: none; color: #ffffff; font-weight: bold;
}
QPushButton#primary:hover { background: #1f63d0; color: #ffffff; }
QPushButton:disabled { color: #a8b4c6; border-color: #edf1f7; }
QComboBox {
    background: #ffffff; border: 1px solid #e4eaf3; border-radius: 9px; padding: 7px 10px;
}
QProgressBar {
    border: none; border-radius: 6px; background: #eef3fb; height: 12px; text-align: center;
}
QProgressBar::chunk { border-radius: 6px; background: #2f7cf6; }
QLabel#title { font-size: 19px; font-weight: bold; }
QLabel#subtitle { color: #6f7f95; font-size: 12px; }
QLabel#result { font-size: 34px; font-weight: bold; }
QLabel#confidence { font-size: 18px; color: #2f7cf6; font-weight: bold; }
"""


def load_users():
    users = {}
    if os.path.exists(USER_INFO_PATH):
        with open(USER_INFO_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = [p for p in re.split(r'[:/\s]+', line) if p]
                if len(parts) == 2:
                    users[parts[0]] = parts[1]
    return users or {'admin': '123456'}


class LoginDialog(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('登录 · 蔬菜图像分类系统（PyQt5）')
        self.setFixedSize(360, 240)
        self.setStyleSheet(STYLE)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 22, 26, 20)
        layout.setSpacing(10)

        title = QLabel('蔬菜图像分类系统')
        title.setObjectName('title')
        sub = QLabel('PyQt5 界面 · 支持 5 种推理模式')
        sub.setObjectName('subtitle')
        layout.addWidget(title)
        layout.addWidget(sub)
        layout.addSpacing(8)

        self.username = QLineEdit('admin')
        self.username.setPlaceholderText('用户名')
        self.password = QLineEdit()
        self.password.setPlaceholderText('密码')
        self.password.setEchoMode(QLineEdit.Password)
        self.password.returnPressed.connect(self.handle_login)
        layout.addWidget(self.username)
        layout.addWidget(self.password)

        button = QPushButton('登 录')
        button.setObjectName('primary')
        button.clicked.connect(self.handle_login)
        layout.addWidget(button)

    def handle_login(self):
        users = load_users()
        name = self.username.text().strip().lower()
        pwd = self.password.text().strip()
        saved = {k.lower(): v for k, v in users.items()}
        if name in saved and saved[name] == pwd:
            self.accept()
        else:
            QMessageBox.warning(self, '登录失败', '用户名或密码错误')


class MainWindow(QWidget):
    def __init__(self, zoo):
        super().__init__()
        self.zoo = zoo
        self.image_path = None
        self.worker = None
        self.eval_worker = None
        self.accuracies = {}

        self.setWindowTitle('蔬菜图像分类系统 · PyQt5')
        self.resize(900, 640)
        self.setStyleSheet(STYLE)
        self.build_ui()
        self.refresh_accuracy_labels()

    def build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel('蔬菜图像分类系统')
        title.setObjectName('title')
        sub = QLabel('教师 CNN · 学生蒸馏 · 集成 · ResNet18 迁移学习 · AlexNet 迁移学习')
        sub.setObjectName('subtitle')
        title_box.addWidget(title)
        title_box.addWidget(sub)
        header.addLayout(title_box)
        header.addStretch()

        status = QLabel('设备：' + str(DEVICE))
        status.setObjectName('subtitle')
        header.addWidget(status)
        root.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(14)
        root.addLayout(body, 1)

        # 左：图片与操作
        left = QGroupBox('① 选择图片')
        left_box = QVBoxLayout(left)
        self.preview = QLabel('尚未选择图片')
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(360, 300)
        self.preview.setStyleSheet('background:#fafcff; border:1px dashed #cdd9ea; border-radius:10px; color:#8b9ab0;')
        left_box.addWidget(self.preview, 1)

        pick = QPushButton('选择图片…')
        pick.clicked.connect(self.pick_image)
        left_box.addWidget(pick)

        self.mode_box = QComboBox()
        for key, text in MODE_LABELS:
            self.mode_box.addItem(text, key)
        # 默认选准确率最高的 ResNet18
        self.mode_box.setCurrentIndex(
            max(0, [k for k, _ in MODE_LABELS].index('transfer')))
        left_box.addWidget(self.mode_box)

        self.btn_predict = QPushButton('开始预测')
        self.btn_predict.setObjectName('primary')
        self.btn_predict.setEnabled(False)
        self.btn_predict.clicked.connect(self.run_predict)
        left_box.addWidget(self.btn_predict)
        body.addWidget(left, 3)

        # 右：结果
        right = QGroupBox('② 预测结果')
        right_box = QVBoxLayout(right)
        self.result_label = QLabel('—')
        self.result_label.setObjectName('result')
        self.confidence_label = QLabel('—')
        self.confidence_label.setObjectName('confidence')
        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setValue(0)

        self.top3_label = QLabel('')
        self.top3_label.setStyleSheet('color:#4b5c74;')
        self.meta_label = QLabel('选择图片后点击「开始预测」')
        self.meta_label.setObjectName('subtitle')

        right_box.addWidget(self.result_label)
        right_box.addWidget(self.confidence_label)
        right_box.addWidget(self.conf_bar)
        right_box.addSpacing(10)
        right_box.addWidget(self.top3_label)
        right_box.addStretch()
        right_box.addWidget(self.meta_label)
        body.addWidget(right, 4)

        # 底部：各模型准确率
        bottom = QGroupBox('各模式测试集准确率')
        grid = QGridLayout(bottom)
        self.acc_labels = {}
        for i, (key, text) in enumerate(MODE_LABELS):
            name = QLabel(text)
            value = QLabel('—')
            value.setFont(QFont('Microsoft YaHei', 12, QFont.Bold))
            self.acc_labels[key] = value
            grid.addWidget(name, 0, i * 2)
            grid.addWidget(value, 0, i * 2 + 1)

        self.btn_eval = QPushButton('评估测试集准确率')
        self.btn_eval.clicked.connect(self.run_evaluate)
        grid.addWidget(self.btn_eval, 1, 0, 1, 10)
        root.addWidget(bottom)

    # ---------- 交互 ----------
    def pick_image(self):
        path, _ = QFileDialog.getOpenFileName(self, '选择图片', '',
                                              '图片文件 (*.jpg *.jpeg *.png *.bmp)')
        if not path:
            return
        self.image_path = path
        pixmap = QPixmap(path).scaled(self.preview.width() - 8, self.preview.height() - 8,
                                      Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview.setPixmap(pixmap)
        self.preview.setStyleSheet('background:#fafcff; border:1px solid #e4eaf3; border-radius:10px;')
        self.btn_predict.setEnabled(True)
        self.meta_label.setText(os.path.basename(path))

    def run_predict(self):
        if not self.image_path:
            return
        mode = self.mode_box.currentData()
        self.btn_predict.setEnabled(False)
        self.btn_predict.setText('预测中…')

        self.worker = PredictWorker(self.zoo, Image.open(self.image_path), mode)
        self.worker.finished_ok.connect(self.on_predicted)
        self.worker.failed.connect(self.on_error)
        self.worker.start()

    def on_predicted(self, label, confidence, top3, elapsed):
        self.result_label.setText(label)
        self.confidence_label.setText(f'{confidence:.2f}%')
        self.conf_bar.setValue(int(round(confidence)))

        lines = ['　'.join([f'{name} {prob:.2f}%' for name, prob in top3])]
        self.top3_label.setText('Top-3：' + lines[0])
        mode_text = dict(MODE_LABELS).get(self.mode_box.currentData(), '')
        self.meta_label.setText(f'{mode_text} · 耗时 {elapsed:.0f} ms')

        self.btn_predict.setEnabled(True)
        self.btn_predict.setText('开始预测')

    def on_error(self, message):
        QMessageBox.critical(self, '预测失败', message)
        self.btn_predict.setEnabled(True)
        self.btn_predict.setText('开始预测')

    def run_evaluate(self):
        mode = self.mode_box.currentData()
        self.btn_eval.setEnabled(False)
        self.btn_eval.setText('评估中…')

        self.eval_worker = EvalWorker(self.zoo, mode)
        self.eval_worker.finished_ok.connect(self.on_evaluated)
        self.eval_worker.failed.connect(self.on_eval_error)
        self.eval_worker.start()

    def on_evaluated(self, mode, acc, total):
        self.accuracies[mode] = acc
        self.acc_labels[mode].setText(f'{acc:.2f}%')
        self.btn_eval.setEnabled(True)
        self.btn_eval.setText('评估测试集准确率')
        self.meta_label.setText(f'评估完成：{total} 张测试图')

    def on_eval_error(self, message):
        QMessageBox.critical(self, '评估失败', message)
        self.btn_eval.setEnabled(True)
        self.btn_eval.setText('评估测试集准确率')

    def refresh_accuracy_labels(self):
        for key, info in self.zoo.meta.items():
            acc = info.get('accuracy')
            if acc is not None:
                self.acc_labels[key].setText(f'{acc * 100:.2f}%')
        if self.zoo.ensemble_ok:
            teacher = self.zoo.meta.get('teacher', {}).get('accuracy')
            student = self.zoo.meta.get('student', {}).get('accuracy')
            if teacher is not None and student is not None:
                self.acc_labels['ensemble'].setText('待评估')
        else:
            self.acc_labels['ensemble'].setText('不可用')


def main():
    app = QApplication(sys.argv)
    login = LoginDialog()
    if login.exec_() != QDialog.Accepted:
        return

    zoo = ModelZoo()
    window = MainWindow(zoo)
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
