# -*- coding: utf-8 -*-
"""
② 训练集 / 测试集划分（8:2）

运行方式：
    python 2.split_data.py

输入：./vegetable_images/<类别>/ 下的原始图片
输出：./vegetable_images_split/train/<类别>/ 与 ./vegetable_images_split/test/<类别>/

要点：
    1. 固定随机种子 42，保证每次划分结果一致、可复现；
    2. 逐类别划分，避免类别不均衡；
    3. 复制（shutil.copy2）而非移动，原始数据保持完整。
"""

import os
import random
import shutil

SOURCE_DIR = './vegetable_images'
TARGET_DIR = './vegetable_images_split'
TRAIN_RATIO = 0.8
RANDOM_SEED = 42

# 统一取一次后缀并转小写判断，避免 Windows 上按后缀多次 glob 造成重复匹配
VALID_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}


def collect_images(dir_path):
    """收集目录下所有合法图片（不区分大小写后缀）"""
    return [
        os.path.join(dir_path, name)
        for name in os.listdir(dir_path)
        if os.path.isfile(os.path.join(dir_path, name))
        and os.path.splitext(name)[1].lower() in VALID_EXTS
    ]


def split_class(class_name):
    """按类别划分，返回 (总张数, 训练张数, 测试张数)"""
    source_path = os.path.join(SOURCE_DIR, class_name)
    train_path = os.path.join(TARGET_DIR, 'train', class_name)
    test_path = os.path.join(TARGET_DIR, 'test', class_name)
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(test_path, exist_ok=True)

    vegetable_images = collect_images(source_path)
    random.shuffle(vegetable_images)                  # 已固定随机种子

    split_idx = int(len(vegetable_images) * TRAIN_RATIO)
    train_images = vegetable_images[:split_idx]
    test_images = vegetable_images[split_idx:]

    for img_path in train_images:
        shutil.copy2(img_path, os.path.join(train_path, os.path.basename(img_path)))
    for img_path in test_images:
        shutil.copy2(img_path, os.path.join(test_path, os.path.basename(img_path)))

    print(f"「{class_name}」：总{len(vegetable_images)}张 → "
          f"训练集{len(train_images)}张 | 测试集{len(test_images)}张")
    return len(vegetable_images), len(train_images), len(test_images)


def main():
    if not os.path.isdir(SOURCE_DIR):
        print(f"未找到原始数据目录：{SOURCE_DIR}")
        print("请先运行 python 1.download_data.py 采集图片，或手动准备数据")
        return

    class_names = sorted([
        name for name in os.listdir(SOURCE_DIR)
        if os.path.isdir(os.path.join(SOURCE_DIR, name))
    ])
    if not class_names:
        print(f"{SOURCE_DIR} 下没有任何类别文件夹，请先采集图片")
        return

    random.seed(RANDOM_SEED)                      # 固定种子，结果可复现

    # 先清空旧的划分结果：否则新增/删减类别后，旧文件会残留在 train/test 里，
    # 造成同一张图同时出现在两侧（数据泄漏）或类别数量对不上
    if os.path.isdir(TARGET_DIR):
        shutil.rmtree(TARGET_DIR)
        print(f"已清理旧的划分目录：{TARGET_DIR}\n")

    print("========== 开始划分训练集/测试集（8:2）==========")
    total = train_total = test_total = 0
    for class_name in class_names:
        n, n_train, n_test = split_class(class_name)
        total += n
        train_total += n_train
        test_total += n_test

    print("\n========== 数据集划分完成 ==========")
    print(f"整体统计：训练集{train_total}张 | 测试集{test_total}张（共{total}张）")
    print(f"输出目录：{os.path.abspath(TARGET_DIR)}")


if __name__ == '__main__':
    main()
