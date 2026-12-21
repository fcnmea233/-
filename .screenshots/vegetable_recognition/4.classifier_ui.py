# -*- coding: utf-8 -*-
"""
④ 图形界面版分类器（本地图片 · Tkinter）

运行方式：
    python 4.classifier_ui.py

流程：
    登录窗口 → 主界面 → 选择图片 → 选择推理模式 → 开始预测 → 显示类别与置信度

支持 5 种推理模式：
    教师 CNN / 学生蒸馏 / 集成 / 迁移学习 ResNet18 / 迁移学习 AlexNet
"""

import os
import re
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageTk

IMG_SIZE = 128
MODEL_DIR = 'models'
TEACHER_PATH = os.path.join(MODEL_DIR, 'vegetable_classification_model.pth')
STUDENT_PATH = os.path.join(MODEL_DIR, 'distilled_vegetable_model.pth')
RESNET_PATH = os.path.join(MODEL_DIR, 'transfer_resnet_model.pth')
ALEXNET_PATH = os.path.join(MODEL_DIR, 'transfer_alexnet_model.pth')

DEFAULT_CLASS_NAMES = ["土豆", "手机", "番茄", "胡萝卜", "茄子", "西兰花", "青椒", "黄瓜"]
FONT = ('Microsoft YaHei', 12)
FONT_TITLE = ('Microsoft YaHei', 18, 'bold')

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

MODE_LABELS = [
    ('teacher', '教师 CNN'),
    ('student', '学生蒸馏'),
    ('ensemble', '集成模型'),
    ('transfer', '迁移学习 ResNet18'),
    ('alexnet', '迁移学习 AlexNet'),
]


def tta_prob(model, tensor):
    """TTA（测试时增强）：原图 + 水平翻转的概率平均，让置信度更稳更高"""
    prob = torch.softmax(model(tensor), dim=1)
    prob_flip = torch.softmax(model(torch.flip(tensor, dims=[3])), dim=1)
    return (prob + prob_flip) / 2.0


class VegetableCNN(nn.Module):
    """必须与 3.train_cnn.py 中的结构完全一致，否则加载权重会 size mismatch"""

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
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_user_info(path='user_info.txt'):
    """读取账号文件，支持 admin:123456 / admin / 123456 / admin 123456 三种写法"""
    users = {}
    if not os.path.exists(path):
        print(f"未找到账号文件 {path}，使用默认账号 admin/123456")
        return {'admin': '123456'}

    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = [p for p in re.split(r'[:/\s]+', line) if p]
            if len(parts) == 2:
                users[parts[0]] = parts[1]
            else:
                print(f"跳过无法识别的账号行：{line}")

    if not users:
        print("账号文件内容无效，使用默认账号 admin/123456")
        users['admin'] = '123456'
    return users


def load_cnn_model(path, device):
    if not os.path.exists(path):
        return None, None, None
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        class_names = checkpoint.get('class_names', DEFAULT_CLASS_NAMES)
        model = VegetableCNN(num_classes=len(class_names))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        accuracy = checkpoint.get('final_accuracy', checkpoint.get('best_test_acc'))
        return model, class_names, accuracy
    except Exception as e:
        print(f"模型加载失败（{path}）：{e}")
        return None, None, None


def load_transfer_model(path, device):
    """加载 ResNet18 / AlexNet 迁移学习模型"""
    if not os.path.exists(path):
        return None, None, None, None
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        class_names = checkpoint.get('class_names', DEFAULT_CLASS_NAMES)
        img_size = checkpoint.get('img_size', 160)
        arch = checkpoint.get('arch', 'resnet18')

        if arch == 'alexnet':
            model = models.alexnet(weights=None)
            model.classifier[6] = nn.Linear(model.classifier[6].in_features, len(class_names))
        else:
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, len(class_names))

        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        accuracy = checkpoint.get('best_test_acc', checkpoint.get('final_accuracy'))
        return model, class_names, accuracy, build_transform(img_size)
    except Exception as e:
        print(f"迁移学习模型加载失败（{path}）：{e}")
        return None, None, None, None


def load_all_models(device):
    """返回 {mode: {'model', 'class_names', 'transform', 'accuracy'}}"""
    zoo = {}
    cnn_transform = build_transform(IMG_SIZE)

    for key, path in (('teacher', TEACHER_PATH), ('student', STUDENT_PATH)):
        model, names, acc = load_cnn_model(path, device)
        if model is not None:
            zoo[key] = {'model': model, 'class_names': names,
                        'transform': cnn_transform, 'accuracy': acc}

    for key, path in (('transfer', RESNET_PATH), ('alexnet', ALEXNET_PATH)):
        model, names, acc, tf = load_transfer_model(path, device)
        if model is not None:
            zoo[key] = {'model': model, 'class_names': names, 'transform': tf, 'accuracy': acc}

    ensemble_ok = ('teacher' in zoo and 'student' in zoo
                   and zoo['teacher']['class_names'] == zoo['student']['class_names'])
    return zoo, ensemble_ok


class LoginWindow:
    """登录窗口：登录成功后 destroy，再创建主界面，避免多窗口事件循环冲突"""

    def __init__(self, root):
        self.root = root
        self.success = False
        self.users = load_user_info()

        root.title("用户登录")
        root.geometry("380x260")
        root.resizable(False, False)

        container = tk.Frame(root, padx=30, pady=20)
        container.pack(expand=True, fill=tk.BOTH)

        tk.Label(container, text="蔬菜图像分类系统", font=FONT_TITLE).pack(pady=(0, 6))
        tk.Label(container, text="请登录后使用", font=FONT, fg='#666').pack(pady=(0, 14))

        tk.Label(container, text="用户名", font=FONT).pack(anchor='w')
        self.username_entry = tk.Entry(container, font=FONT, width=28)
        self.username_entry.pack(pady=(2, 10), ipady=3)
        self.username_entry.insert(0, 'admin')

        tk.Label(container, text="密码", font=FONT).pack(anchor='w')
        self.password_entry = tk.Entry(container, font=FONT, width=28, show='*')
        self.password_entry.pack(pady=(2, 14), ipady=3)

        tk.Button(container, text="登录", font=FONT, width=12,
                  command=self.check_login).pack()
        self.password_entry.bind('<Return>', lambda event: self.check_login())

        self.username_entry.focus_set()

    def check_login(self):
        username = self.username_entry.get().strip().lower()   # 用户名忽略大小写
        password = self.password_entry.get().strip()           # 密码区分大小写、去首尾空格

        if not username or not password:
            messagebox.showwarning("提示", "请输入用户名和密码！")
            return

        saved = {name.lower(): pwd for name, pwd in self.users.items()}
        if username in saved and saved[username] == password:
            self.success = True
            self.root.destroy()
        else:
            messagebox.showerror("登录失败", "用户名或密码错误！")
            self.password_entry.delete(0, tk.END)


class VegetableClassifierApp:
    """主界面：选图 → 选模式 → 预测 → 显示结果"""

    def __init__(self, root):
        self.root = root
        root.title("蔬菜图像分类系统")
        root.geometry("660x780")
        root.resizable(False, False)

        self.current_image_path = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.zoo, self.ensemble_ok = load_all_models(self.device)

        tk.Label(root, text="蔬菜图像分类系统", font=FONT_TITLE).pack(pady=(16, 4))

        loaded = [dict(MODE_LABELS)[k] for k in ('teacher', 'student', 'transfer', 'alexnet') if k in self.zoo]
        if loaded:
            info = f"已加载模型：{'、'.join(loaded)} | 设备：{self.device}"
            color = '#188038'
        else:
            info = "未找到模型文件，仍可运行界面但无法预测"
            color = '#d93025'
        tk.Label(root, text=info, font=('Microsoft YaHei', 10), fg=color,
                 wraplength=600, justify=tk.CENTER).pack(pady=(0, 8))

        # 模式选择
        mode_frame = tk.Frame(root)
        mode_frame.pack(pady=4)
        tk.Label(mode_frame, text="推理模式：", font=FONT).pack(side=tk.LEFT)

        self.mode_var = tk.StringVar()
        self.mode_combo = ttk.Combobox(mode_frame, textvariable=self.mode_var,
                                       font=FONT, width=24, state='readonly')
        self.mode_options = []
        for key, text in MODE_LABELS:
            if key == 'ensemble':
                if not self.ensemble_ok:
                    continue
                label = '集成模型（教师+学生）'
            elif key in self.zoo:
                acc = self.zoo[key].get('accuracy')
                label = f'{text}（{acc * 100:.2f}%）' if acc is not None else text
            else:
                continue
            self.mode_options.append((label, key))
            self.mode_combo['values'] = [item[0] for item in self.mode_options]

        if self.mode_options:
            # 默认选准确率最高的模式（迁移学习 ResNet18），单张置信度也更可靠
            default_index = next((i for i, (_, key) in enumerate(self.mode_options)
                                  if key == 'transfer'), 0)
            self.mode_combo.current(default_index)
        self.mode_combo.pack(side=tk.LEFT, padx=6)

        button_frame = tk.Frame(root)
        button_frame.pack(pady=8)
        tk.Button(button_frame, text="选择蔬菜图片", font=FONT, width=16,
                  command=self.select_image).pack(side=tk.LEFT, padx=10)
        self.predict_button = tk.Button(button_frame, text="开始预测", font=FONT, width=16,
                                        state=tk.DISABLED, command=self.predict_image)
        self.predict_button.pack(side=tk.LEFT, padx=10)

        # pack_propagate(False) 固定显示区域尺寸，避免图片过大把结果区挤出窗口
        self.image_frame = tk.Frame(root, width=520, height=290, bg='#f5f5f5',
                                    relief=tk.SUNKEN, borderwidth=1)
        self.image_frame.pack(pady=12, padx=40)
        self.image_frame.pack_propagate(False)

        self.image_label = tk.Label(self.image_frame, bg='#f5f5f5',
                                    text="尚未选择图片", font=FONT, fg='#888')
        self.image_label.pack(expand=True, fill=tk.BOTH)

        self.result_label = tk.Label(root, text="预测结果：—", font=('Microsoft YaHei', 16, 'bold'),
                                     fg='#1a73e8', wraplength=520, justify=tk.CENTER)
        self.result_label.pack(pady=(6, 4))

        self.confidence_label = tk.Label(root, text="置信度：—", font=FONT, fg='#333')
        self.confidence_label.pack(pady=(0, 4))

        self.top3_label = tk.Label(root, text="", font=('Microsoft YaHei', 10), fg='#555')
        self.top3_label.pack(pady=(0, 6))

        self.hint_label = tk.Label(root, text="支持 JPG / PNG / BMP 格式，建议使用主体清晰的图片",
                                   font=('Microsoft YaHei', 10), fg='#888')
        self.hint_label.pack(pady=(0, 12))

    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="选择蔬菜图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")])
        if not file_path:
            return

        self.current_image_path = file_path
        self.show_image(file_path)
        self.predict_button.config(state=tk.NORMAL)
        self.result_label.config(text="预测结果：—")
        self.confidence_label.config(text="置信度：—")
        self.top3_label.config(text="")

    def show_image(self, file_path):
        try:
            image = Image.open(file_path).convert('RGB')
        except Exception as e:
            messagebox.showerror("打开失败", f"无法读取该图片：{e}")
            return

        image.thumbnail((500, 270))            # 等比缩放到显示区域
        photo = ImageTk.PhotoImage(image)
        self.image_label.config(image=photo, text="")
        self.image_label.photo = photo         # 必须持有引用，否则被回收后显示空白

    def current_mode(self):
        index = self.mode_combo.current()
        if index < 0 or index >= len(self.mode_options):
            return None
        return self.mode_options[index][1]

    def predict(self, image, mode):
        """返回 (类别, 置信度, top3)"""
        rgb = image.convert('RGB')
        with torch.no_grad():
            if mode == 'ensemble':
                tensor = self.zoo['teacher']['transform'](rgb).unsqueeze(0).to(self.device)
                # 两个模型各自做 TTA，再对概率取平均
                prob = (tta_prob(self.zoo['teacher']['model'], tensor)
                        + tta_prob(self.zoo['student']['model'], tensor)) / 2.0
                names = self.zoo['teacher']['class_names']
            else:
                entry = self.zoo[mode]
                tensor = entry['transform'](rgb).unsqueeze(0).to(self.device)
                prob = tta_prob(entry['model'], tensor)
                names = entry['class_names']

            prob = prob[0]
            confidence, pred_idx = torch.max(prob, 0)
            top_prob, top_idx = torch.topk(prob, k=min(3, prob.size(0)))

        top3 = [(names[i], round(p * 100, 2)) for p, i in zip(top_prob.tolist(), top_idx.tolist())]
        return names[pred_idx.item()], round(confidence.item() * 100, 2), top3

    def predict_image(self):
        if not self.zoo:
            messagebox.showwarning("提示", "未找到模型文件，请先运行训练脚本生成模型")
            return
        if not self.current_image_path:
            messagebox.showwarning("提示", "请先选择一张蔬菜图片！")
            return

        mode = self.current_mode()
        if mode is None:
            messagebox.showwarning("提示", "请先选择推理模式！")
            return

        try:
            image = Image.open(self.current_image_path)
            pred_class, confidence, top3 = self.predict(image, mode)

            self.result_label.config(text=f"预测结果：{pred_class}")
            self.confidence_label.config(text=f"置信度：{confidence}%")
            detail = '　'.join([f'{name} {prob:.2f}%' for name, prob in top3])
            self.top3_label.config(text=f"Top-3：{detail}")
        except Exception as e:
            messagebox.showerror("预测失败", f"预测过程出错：{e}")


def main():
    login_root = tk.Tk()
    login = LoginWindow(login_root)
    login_root.mainloop()

    if not login.success:
        return

    root = tk.Tk()
    VegetableClassifierApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
