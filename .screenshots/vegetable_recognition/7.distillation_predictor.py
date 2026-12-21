# -*- coding: utf-8 -*-
"""
⑦ 集成预测界面（教师 + 学生，支持摄像头）

运行方式：
    python 7.distillation_predictor.py

功能：
    1. 同时加载教师模型与学生模型，并校验类别数 / 类别顺序是否一致；
    2. 三种预测模式：单模型·教师、单模型·学生、集成模型（logits 平均后再 softmax）；
    3. 一个「执行预测」按钮同时服务本地图片与摄像头画面；
    4. 集成准确率评估已实现（后台线程 + 队列回传），默认未接按钮，取消注释即可使用。
"""

import os
import queue
import re
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image, ImageTk

IMG_SIZE = 128
BATCH_SIZE = 16
FONT = ('Microsoft YaHei', 12)
FONT_TITLE = ('Microsoft YaHei', 18, 'bold')

CAMERA_WIDTH, CAMERA_HEIGHT = 780, 400
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
TEST_DIR = './vegetable_images_split/test'

MODE_TEACHER = 'teacher'
MODE_STUDENT = 'student'
MODE_ENSEMBLE = 'ensemble'


def tta_prob(model, tensor):
    """TTA（测试时增强）：原图 + 水平翻转的概率平均，让置信度更稳更高"""
    prob = torch.softmax(model(tensor), dim=1)
    prob_flip = torch.softmax(model(torch.flip(tensor, dims=[3])), dim=1)
    return (prob + prob_flip) / 2.0


class VegetableCNN(nn.Module):
    """必须与训练脚本中的结构完全一致"""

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


def load_single_model(model_path, device):
    """加载单个模型，返回 (model, class_names, num_classes)，失败返回 (None, [], 0)"""
    if not os.path.exists(model_path):
        print(f"模型文件不存在：{model_path}")
        return None, [], 0
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        class_names = checkpoint.get('class_names', [])
        if not class_names:
            print(f"模型中缺少 class_names：{model_path}")
            return None, [], 0
        model = VegetableCNN(num_classes=len(class_names))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        return model, class_names, len(class_names)
    except Exception as e:
        print(f"模型加载失败（{model_path}）：{e}")
        return None, [], 0


def load_ensemble_models(teacher_path, student_path, device):
    """加载教师 + 学生，并做类别一致性校验"""
    teacher_model, teacher_classes, teacher_num = load_single_model(teacher_path, device)
    student_model, student_classes, student_num = load_single_model(student_path, device)

    if teacher_model is None and student_model is None:
        messagebox.showwarning("提示",
                               "未找到可用的模型文件！\n"
                               "请先运行 3.train_cnn.py 与 6.distillation_cnn.py")
        return None, None, device, []

    if teacher_model is not None and student_model is not None:
        # 类别数 / 顺序必须一致，否则同一索引在两边含义不同，集成结果会完全错误
        if teacher_num != student_num:
            messagebox.showerror("错误",
                                 f"类别数不一致！\n教师：{teacher_num} | 学生：{student_num}")
            return None, None, device, []
        if teacher_classes != student_classes:
            messagebox.showerror("错误",
                                 f"类别顺序不一致！\n教师：{teacher_classes}\n学生：{student_classes}")
            return None, None, device, []

    class_names = teacher_classes or student_classes
    return teacher_model, student_model, device, class_names


def build_test_loader():
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    dataset = datasets.ImageFolder(root=TEST_DIR, transform=val_transform)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0), dataset.classes


def evaluate_ensemble_accuracy(teacher_model, student_model, device):
    """在测试集上分别计算教师、学生、集成准确率，返回 (teacher_acc, student_acc, ensemble_acc)"""
    test_loader, _ = build_test_loader()

    teacher_correct = student_correct = ensemble_correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            teacher_logits = teacher_model(images)
            student_logits = student_model(images)
            ensemble_logits = (teacher_logits + student_logits) / 2.0

            _, teacher_preds = torch.max(teacher_logits, 1)
            _, student_preds = torch.max(student_logits, 1)
            _, ensemble_preds = torch.max(ensemble_logits, 1)

            teacher_correct += (teacher_preds == labels).sum().item()
            student_correct += (student_preds == labels).sum().item()
            ensemble_correct += (ensemble_preds == labels).sum().item()
            total += labels.size(0)

    return (teacher_correct / total, student_correct / total, ensemble_correct / total)


def open_camera(index=0, width=CAMERA_WIDTH, height=CAMERA_HEIGHT, warmup_reads=5):
    """DSHOW 优先、MSMF 兜底；预热丢掉设备未就绪时的无效首帧"""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(warmup_reads):
            ret, _ = cap.read()
            if ret:
                return cap
            time.sleep(0.1)
        cap.release()
    return None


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
        users['admin'] = '123456'
    return users


class LoginWindow:
    """登录窗口：登录成功后 destroy，再创建主界面"""

    def __init__(self, root):
        self.root = root
        self.success = False
        self.users = load_user_info()

        root.title("用户登录")
        root.geometry("380x260")
        root.resizable(False, False)

        container = tk.Frame(root, padx=30, pady=20)
        container.pack(expand=True, fill=tk.BOTH)

        tk.Label(container, text="蔬菜分类 · 集成预测系统", font=FONT_TITLE).pack(pady=(0, 6))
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
        username = self.username_entry.get().strip().lower()
        password = self.password_entry.get().strip()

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
    def __init__(self, root, teacher_model_path, student_model_path):
        self.root = root
        root.title("蔬菜分类 · 教师/学生/集成预测")
        root.geometry("820x820")
        root.resizable(False, False)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.teacher_model, self.student_model, self.device, self.class_names = \
            load_ensemble_models(teacher_model_path, student_model_path, self.device)

        self.current_image = None      # PIL 图片（本地图片）
        self.current_frame = None      # BGR ndarray（摄像头帧）
        self.cap = None
        self.is_camera_open = False
        self.frame_queue = queue.Queue(maxsize=1)
        self.result_queue = queue.Queue()
        self.progress = None

        self.mode_var = tk.StringVar(value=MODE_ENSEMBLE)

        tk.Label(root, text="蔬菜分类 · 教师 / 学生 / 集成预测", font=FONT_TITLE).pack(pady=(12, 6))

        status_parts = []
        status_parts.append("教师模型：已加载" if self.teacher_model else "教师模型：未加载")
        status_parts.append("学生模型：已加载" if self.student_model else "学生模型：未加载")
        if self.class_names:
            status_parts.append(f"类别：{'、'.join(self.class_names)}")
        status_parts.append(f"设备：{self.device}")
        color = '#188038' if (self.teacher_model and self.student_model) else '#d93025'
        tk.Label(root, text=" | ".join(status_parts), font=('Microsoft YaHei', 10),
                 fg=color, wraplength=760, justify=tk.CENTER).pack(pady=(0, 8))

        # 预测模式
        mode_frame = tk.LabelFrame(root, text="预测模式", font=FONT, padx=12, pady=6)
        mode_frame.pack(pady=4, fill=tk.X, padx=40)
        ttk.Radiobutton(mode_frame, text="单模型 · 教师", value=MODE_TEACHER,
                        variable=self.mode_var).pack(side=tk.LEFT, padx=12)
        ttk.Radiobutton(mode_frame, text="单模型 · 学生", value=MODE_STUDENT,
                        variable=self.mode_var).pack(side=tk.LEFT, padx=12)
        ttk.Radiobutton(mode_frame, text="集成模型", value=MODE_ENSEMBLE,
                        variable=self.mode_var).pack(side=tk.LEFT, padx=12)

        # 数据源按钮
        source_frame = tk.Frame(root)
        source_frame.pack(pady=8)
        tk.Button(source_frame, text="选择本地图片", font=FONT, width=14,
                  command=self.select_image).pack(side=tk.LEFT, padx=8)
        self.open_camera_button = tk.Button(source_frame, text="打开摄像头", font=FONT, width=14,
                                            command=self.start_camera)
        self.open_camera_button.pack(side=tk.LEFT, padx=8)
        self.close_camera_button = tk.Button(source_frame, text="关闭摄像头", font=FONT, width=14,
                                             state=tk.DISABLED, command=self.stop_camera)
        self.close_camera_button.pack(side=tk.LEFT, padx=8)

        # 固定尺寸的显示区域
        self.display_frame = tk.Frame(root, width=CAMERA_WIDTH, height=CAMERA_HEIGHT,
                                      bg='#f5f5f5', relief=tk.SUNKEN, borderwidth=1)
        self.display_frame.pack(pady=10)
        self.display_frame.pack_propagate(False)

        self.display_label = tk.Label(self.display_frame, bg='#f5f5f5', fg='#888',
                                      font=FONT, text="请选择本地图片，或打开摄像头")
        self.display_label.pack(expand=True, fill=tk.BOTH)

        action_frame = tk.Frame(root)
        action_frame.pack(pady=6)
        tk.Button(action_frame, text="执行预测", font=('Microsoft YaHei', 13, 'bold'),
                  width=18, command=self.predict_button_click).pack(side=tk.LEFT, padx=8)
        # 如需恢复评估按钮，取消下一行注释即可
        # tk.Button(action_frame, text="评估集成准确率", font=FONT, width=16,
        #           command=self.eval_ensemble_accuracy).pack(side=tk.LEFT, padx=8)

        self.result_label = tk.Label(root, text="预测结果：—", font=('Microsoft YaHei', 16, 'bold'),
                                     fg='#1a73e8', wraplength=740, justify=tk.CENTER)
        self.result_label.pack(pady=(6, 2))

        self.confidence_label = tk.Label(root, text="置信度：—", font=FONT, fg='#333')
        self.confidence_label.pack(pady=(0, 4))

        self.detail_label = tk.Label(root, text="", font=('Microsoft YaHei', 10), fg='#666',
                                     wraplength=740, justify=tk.CENTER)
        self.detail_label.pack(pady=(0, 8))

        root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---------------- 数据源 ----------------

    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="选择蔬菜图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")])
        if not file_path:
            return
        try:
            image = Image.open(file_path).convert('RGB')
        except Exception as e:
            messagebox.showerror("打开失败", f"无法读取该图片：{e}")
            return

        self.current_image = image
        preview = image.copy()
        preview.thumbnail((CAMERA_WIDTH - 20, CAMERA_HEIGHT - 20))
        photo = ImageTk.PhotoImage(preview)
        self.display_label.config(image=photo, text="")
        self.display_label.photo = photo          # 必须持有引用
        self.result_label.config(text="预测结果：—")
        self.confidence_label.config(text="置信度：—")
        self.detail_label.config(text="")

    def start_camera(self):
        if self.teacher_model is None and self.student_model is None:
            messagebox.showwarning("提示", "没有可用的模型，无法预测")
            return
        if self.is_camera_open:
            return

        cap = open_camera(0)
        if cap is None:
            messagebox.showerror("打开摄像头失败",
                                 "未能打开默认摄像头。\n"
                                 "请检查：摄像头是否被其他程序占用、"
                                 "Windows 相机隐私权限是否开启、或尝试更换摄像头索引。")
            return

        self.cap = cap
        self.is_camera_open = True
        self.open_camera_button.config(state=tk.DISABLED)
        self.close_camera_button.config(state=tk.NORMAL)

        self.camera_thread = threading.Thread(target=self.camera_read_loop, daemon=True)
        self.camera_thread.start()
        self.update_camera_display()

    def camera_read_loop(self):
        """子线程：只读帧入队，容量 1，始终保留最新帧"""
        while self.is_camera_open and self.cap:
            ret, frame = self.cap.read()
            if not ret:
                self.is_camera_open = False
                if self.cap:
                    self.cap.release()
                    self.cap = None
                self.root.after(0, self.reset_camera_ui)
                break

            frame = cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))
            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
                self.frame_queue.put_nowait(frame)

    def update_camera_display(self):
        """主线程定时取帧刷新，所有 Tk 操作都在这里完成"""
        if not self.is_camera_open:
            return
        try:
            frame = self.frame_queue.get_nowait()
            self.current_frame = frame
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(image=Image.fromarray(img_rgb))
            self.display_label.config(image=photo, text="")
            self.display_label.photo = photo
        except queue.Empty:
            pass
        self.root.after(30, self.update_camera_display)

    def stop_camera(self):
        if not self.is_camera_open and self.cap is None:
            return
        self.is_camera_open = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.reset_camera_ui()

    def reset_camera_ui(self):
        self.current_frame = None
        self.open_camera_button.config(state=tk.NORMAL)
        self.close_camera_button.config(state=tk.DISABLED)
        self.display_label.config(image='', text="摄像头已关闭")
        self.display_label.photo = None

    # ---------------- 预测 ----------------

    def predict_button_click(self):
        """统一入口：优先摄像头当前帧，其次本地图片"""
        if self.is_camera_open and self.current_frame is not None:
            self._predict_with_frame(self.current_frame)
        elif self.current_image is not None:
            self._predict_with_frame(self.current_image)
        else:
            messagebox.showwarning("提示", "请先选择本地图片或打开摄像头！")

    def _predict_with_frame(self, frame):
        if self.teacher_model is None and self.student_model is None:
            messagebox.showwarning("提示", "没有可用的模型，请先训练模型")
            return

        try:
            if isinstance(frame, np.ndarray):                    # 摄像头帧（BGR）
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            else:                                                # 本地图片（PIL）
                image = frame.convert('RGB')

            transform = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
            img_tensor = transform(image).unsqueeze(0).to(self.device)

            mode = self.mode_var.get()
            with torch.no_grad():
                if mode == MODE_TEACHER:
                    if self.teacher_model is None:
                        messagebox.showwarning("提示", "教师模型未加载")
                        return
                    prob = tta_prob(self.teacher_model, img_tensor)
                    mode_text = "单模型 · 教师"
                elif mode == MODE_STUDENT:
                    if self.student_model is None:
                        messagebox.showwarning("提示", "学生模型未加载")
                        return
                    prob = tta_prob(self.student_model, img_tensor)
                    mode_text = "单模型 · 学生"
                else:
                    if self.teacher_model is None or self.student_model is None:
                        messagebox.showwarning("提示", "集成模式需要同时加载教师与学生模型")
                        return
                    # 两个模型各自做 TTA，再对概率取平均
                    prob = (tta_prob(self.teacher_model, img_tensor)
                            + tta_prob(self.student_model, img_tensor)) / 2.0
                    mode_text = "集成模型"

                confidence, pred_idx = torch.max(prob, 1)

            pred_class = self.class_names[pred_idx.item()]
            confidence = round(confidence.item() * 100, 2)

            self.result_label.config(text=f"预测结果：{pred_class}")
            self.confidence_label.config(text=f"置信度：{confidence}%")

            top_prob, top_idx = torch.topk(prob, k=min(3, prob.size(1)), dim=1)
            details = "、".join(
                f"{self.class_names[i]} {p * 100:.1f}%"
                for p, i in zip(top_prob[0].tolist(), top_idx[0].tolist()))
            self.detail_label.config(text=f"模式：{mode_text} | Top-3：{details}")
        except Exception as e:
            messagebox.showerror("预测失败", f"预测过程出错：{e}")

    # ---------------- 集成准确率评估（后台线程 + 队列回传） ----------------

    def eval_ensemble_accuracy(self):
        if self.teacher_model is None or self.student_model is None:
            messagebox.showwarning("提示", "评估集成准确率需要教师与学生模型同时存在")
            return
        if not os.path.isdir(TEST_DIR):
            messagebox.showwarning("提示", f"未找到测试集目录：{TEST_DIR}")
            return

        self.progress = ttk.Progressbar(self.root, mode='indeterminate', length=320)
        self.progress.pack(pady=4)
        self.progress.start(12)

        threading.Thread(target=self._eval_worker, daemon=True).start()
        self.root.after(100, self._poll_eval_result)

    def _eval_worker(self):
        try:
            teacher_acc, student_acc, ensemble_acc = evaluate_ensemble_accuracy(
                self.teacher_model, self.student_model, self.device)
            self.result_queue.put((teacher_acc, student_acc, ensemble_acc, "评估成功"))
        except Exception as e:
            self.result_queue.put((None, None, None, f"评估失败：{e}"))

    def _poll_eval_result(self):
        try:
            teacher_acc, student_acc, ensemble_acc, msg = self.result_queue.get_nowait()
        except queue.Empty:
            self.root.after(100, self._poll_eval_result)
            return

        if self.progress is not None:
            self.progress.stop()
            self.progress.destroy()
            self.progress = None

        if teacher_acc is None:
            messagebox.showerror("评估失败", msg)
            return

        messagebox.showinfo("集成准确率评估结果",
                            f"教师模型：{teacher_acc * 100:.2f}%\n"
                            f"学生模型：{student_acc * 100:.2f}%\n"
                            f"集成模型：{ensemble_acc * 100:.2f}%")

    def on_close(self):
        self.is_camera_open = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.root.destroy()


def main():
    login_root = tk.Tk()
    login = LoginWindow(login_root)
    login_root.mainloop()

    if not login.success:
        return

    root = tk.Tk()
    TEACHER_MODEL_PATH = "models/vegetable_classification_model.pth"
    STUDENT_MODEL_PATH = "models/distilled_vegetable_model.pth"
    VegetableClassifierApp(root, TEACHER_MODEL_PATH, STUDENT_MODEL_PATH)
    root.mainloop()


if __name__ == '__main__':
    main()
