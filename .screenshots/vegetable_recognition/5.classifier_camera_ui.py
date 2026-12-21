# -*- coding: utf-8 -*-
"""
⑤ 图形界面版分类器（支持摄像头）

运行方式：
    python 5.classifier_camera_ui.py

在 ④ 的基础上新增：
    打开 / 关闭摄像头、实时画面预览、拍照预测

线程模型：
    子线程只负责读帧并放入容量为 1 的队列；
    所有 Tkinter 控件操作（含 PhotoImage 创建）都在主线程用 root.after() 完成。
"""

import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageTk

IMG_SIZE = 128
MODEL_PATH = 'models/vegetable_classification_model.pth'
DEFAULT_CLASS_NAMES = ["土豆", "手机", "番茄", "胡萝卜", "茄子", "西兰花", "青椒", "黄瓜"]
FONT = ('Microsoft YaHei', 12)
FONT_TITLE = ('Microsoft YaHei', 18, 'bold')

CAMERA_WIDTH, CAMERA_HEIGHT = 700, 380
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class VegetableCNN(nn.Module):
    """必须与 3.train_cnn.py 中的结构完全一致"""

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


def load_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if not os.path.exists(MODEL_PATH):
        return None, device, DEFAULT_CLASS_NAMES
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        class_names = checkpoint.get('class_names', DEFAULT_CLASS_NAMES)
        model = VegetableCNN(num_classes=len(class_names))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        return model, device, class_names
    except Exception as e:
        print(f"模型加载失败：{e}")
        return None, device, DEFAULT_CLASS_NAMES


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


class VegetableClassifierApp:
    def __init__(self, root):
        self.root = root
        root.title("蔬菜图像分类系统（摄像头版）")
        root.geometry("780x780")
        root.resizable(False, False)

        self.current_image_path = None     # 本地图片路径
        self.current_frame = None          # 摄像头最新一帧（BGR ndarray）
        self.cap = None
        self.is_camera_open = False
        self.frame_queue = queue.Queue(maxsize=1)

        self.model, self.device, self.class_names = load_model()

        tk.Label(root, text="蔬菜图像分类系统（摄像头版）", font=FONT_TITLE).pack(pady=(12, 4))

        if self.model is not None:
            info = f"模型已加载 | 设备：{self.device} | 类别：{'、'.join(self.class_names)}"
            color = '#188038'
        else:
            info = "未找到模型文件，仍可运行界面但无法预测"
            color = '#d93025'
        tk.Label(root, text=info, font=('Microsoft YaHei', 10), fg=color,
                 wraplength=720, justify=tk.CENTER).pack(pady=(0, 8))

        local_frame = tk.Frame(root)
        local_frame.pack(pady=2)
        tk.Button(local_frame, text="选择本地图片", font=FONT, width=14,
                  command=self.select_image).pack(side=tk.LEFT, padx=8)
        self.predict_button = tk.Button(local_frame, text="开始预测", font=FONT, width=14,
                                        state=tk.DISABLED, command=self.predict_image)
        self.predict_button.pack(side=tk.LEFT, padx=8)

        camera_frame = tk.Frame(root)
        camera_frame.pack(pady=6)
        self.open_camera_button = tk.Button(camera_frame, text="打开摄像头", font=FONT, width=14,
                                            command=self.start_camera)
        self.open_camera_button.pack(side=tk.LEFT, padx=8)
        self.snapshot_button = tk.Button(camera_frame, text="拍照预测", font=FONT, width=14,
                                         state=tk.DISABLED, command=self.snapshot_and_predict)
        self.snapshot_button.pack(side=tk.LEFT, padx=8)
        self.close_camera_button = tk.Button(camera_frame, text="关闭摄像头", font=FONT, width=14,
                                             state=tk.DISABLED, command=self.stop_camera)
        self.close_camera_button.pack(side=tk.LEFT, padx=8)

        # 固定显示区域大小，避免图片把下方结果区挤出窗口
        self.display_frame = tk.Frame(root, width=CAMERA_WIDTH, height=CAMERA_HEIGHT,
                                      bg='#f5f5f5', relief=tk.SUNKEN, borderwidth=1)
        self.display_frame.pack(pady=10)
        self.display_frame.pack_propagate(False)

        self.display_label = tk.Label(self.display_frame, bg='#f5f5f5', fg='#888',
                                      font=FONT, text="尚未选择图片，也未打开摄像头")
        self.display_label.pack(expand=True, fill=tk.BOTH)

        self.result_label = tk.Label(root, text="预测结果：—", font=('Microsoft YaHei', 16, 'bold'),
                                     fg='#1a73e8', wraplength=700, justify=tk.CENTER)
        self.result_label.pack(pady=(4, 2))

        self.confidence_label = tk.Label(root, text="置信度：—", font=FONT, fg='#333')
        self.confidence_label.pack(pady=(0, 6))

        self.status_label = tk.Label(root, text="摄像头未开启", font=('Microsoft YaHei', 10), fg='#888')
        self.status_label.pack(pady=(0, 10))

        root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---------------- 本地图片 ----------------

    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="选择蔬菜图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")])
        if not file_path:
            return
        self.current_image_path = file_path
        self.show_local_image(file_path)
        self.predict_button.config(state=tk.NORMAL)
        self.result_label.config(text="预测结果：—")
        self.confidence_label.config(text="置信度：—")

    def show_local_image(self, file_path):
        try:
            image = Image.open(file_path).convert('RGB')
        except Exception as e:
            messagebox.showerror("打开失败", f"无法读取该图片：{e}")
            return
        image.thumbnail((CAMERA_WIDTH - 20, CAMERA_HEIGHT - 20))
        photo = ImageTk.PhotoImage(image)
        self.display_label.config(image=photo, text="")
        self.display_label.photo = photo          # 必须持有引用

    def predict_image(self):
        if self.model is None:
            messagebox.showwarning("提示", "未找到模型文件，请先运行 python 3.train_cnn.py 训练模型")
            return
        if not self.current_image_path:
            messagebox.showwarning("提示", "请先选择一张本地图片！")
            return
        try:
            image = Image.open(self.current_image_path).convert('RGB')
            self._set_result(*self.predict_pil(image))
        except Exception as e:
            messagebox.showerror("预测失败", f"预测过程出错：{e}")

    # ---------------- 摄像头 ----------------

    def start_camera(self):
        if self.model is None:
            messagebox.showwarning("提示", "未找到模型文件，请先训练模型再使用摄像头预测")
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
        self.current_frame = None
        self.status_label.config(text="摄像头已开启（实时预览中）", fg='#188038')
        self.open_camera_button.config(state=tk.DISABLED)
        self.snapshot_button.config(state=tk.NORMAL)
        self.close_camera_button.config(state=tk.NORMAL)

        self.camera_thread = threading.Thread(target=self.camera_read_loop, daemon=True)
        self.camera_thread.start()
        self.update_camera_display()

    def camera_read_loop(self):
        """子线程：只读帧并放入队列，绝不操作任何 Tk 控件"""
        while self.is_camera_open and self.cap:
            ret, frame = self.cap.read()
            if not ret:                         # 读帧失败：释放并交回主线程复位
                self.is_camera_open = False
                if self.cap:
                    self.cap.release()
                    self.cap = None
                self.root.after(0, self.reset_camera_ui)
                break

            frame = cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))
            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:                  # 队列满则丢旧帧，保证实时性
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
                self.frame_queue.put_nowait(frame)

    def update_camera_display(self):
        """主线程定时取帧刷新（约 33 FPS），所有 Tk 操作在这里完成"""
        if not self.is_camera_open:
            return
        try:
            frame = self.frame_queue.get_nowait()
            self.current_frame = frame
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # OpenCV BGR → RGB
            photo = ImageTk.PhotoImage(image=Image.fromarray(img_rgb))
            self.display_label.config(image=photo, text="")
            self.display_label.photo = photo
        except queue.Empty:
            pass
        self.root.after(30, self.update_camera_display)

    def snapshot_and_predict(self):
        if self.model is None:
            messagebox.showwarning("提示", "未找到模型文件，无法预测")
            return
        if self.current_frame is None:
            messagebox.showwarning("提示", "摄像头画面尚未就绪，请稍后再试")
            return
        try:
            img_rgb = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(img_rgb)
            self._set_result(*self.predict_pil(image))
        except Exception as e:
            messagebox.showerror("预测失败", f"预测过程出错：{e}")

    def stop_camera(self):
        if not self.is_camera_open and self.cap is None:
            return
        self.is_camera_open = False
        if self.cap is not None:
            self.cap.release()                 # 必须释放，否则下次打不开
            self.cap = None
        self.reset_camera_ui()

    def reset_camera_ui(self):
        self.current_frame = None
        self.snapshot_button.config(state=tk.DISABLED)
        self.close_camera_button.config(state=tk.DISABLED)
        self.open_camera_button.config(state=tk.NORMAL)
        self.status_label.config(text="摄像头未开启", fg='#888')
        self.display_label.config(image='', text="摄像头已关闭")
        self.display_label.photo = None

    # ---------------- 推理 ----------------

    def predict_pil(self, image):
        """对 PIL 图片预测，返回 (类别名, 置信度百分比)"""
        transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        img_tensor = transform(image.convert('RGB')).unsqueeze(0).to(self.device)
        with torch.no_grad():
            # TTA：原图 + 水平翻转的概率平均，置信度更稳更高
            prob = (torch.softmax(self.model(img_tensor), dim=1)
                    + torch.softmax(self.model(torch.flip(img_tensor, dims=[3])), dim=1)) / 2.0
            confidence, pred_idx = torch.max(prob, 1)
        return self.class_names[pred_idx.item()], round(confidence.item() * 100, 2)

    def _set_result(self, pred_class, confidence):
        self.result_label.config(text=f"预测结果：{pred_class}")
        self.confidence_label.config(text=f"置信度：{confidence}%")

    def on_close(self):
        if self.is_camera_open:
            self.is_camera_open = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.root.destroy()


def main():
    root = tk.Tk()
    VegetableClassifierApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
