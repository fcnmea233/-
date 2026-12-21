# -*- coding: utf-8 -*-
"""
生成 wiki/ 和 dishes/ 目录下的图片。

wiki/ —— 从 vegetable_images_split/test/{蔬菜}/ 随机挑一张，16:9 center crop + resize 到 1280x720
dishes/ —— 用 text_to_image API 生成每种蔬菜对应的 3 张菜肴图（landscape_16_9），再 resize 到 1280x720
"""

import os
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path
from PIL import Image

# 基础路径
BASE_DIR = Path(__file__).resolve().parent
IMG_DIR = BASE_DIR / "web" / "static" / "img"
SPLIT_DIR = BASE_DIR / "vegetable_images_split" / "test"
WIKI_DIR = IMG_DIR / "wiki"
DISHES_DIR = IMG_DIR / "dishes"

# 需要处理的 8 种蔬菜（任务明确列出的）
WIKI_VEGS = ["土豆", "手机", "番茄", "胡萝卜", "茄子", "西兰花", "青椒", "黄瓜"]

# 每种蔬菜对应的 3 道菜名
DISH_MAPPING = {
    "土豆": ["酸辣土豆丝", "土豆炖牛肉", "拔丝土豆"],
    "番茄": ["番茄炒蛋", "番茄牛腩", "番茄蛋汤"],
    "胡萝卜": ["胡萝卜炒肉", "胡萝卜丝", "胡萝卜排骨汤"],
    "茄子": ["红烧茄子", "鱼香茄子", "烤茄子"],
    "西兰花": ["蒜蓉西兰花", "西兰花炒虾", "西兰花汤"],
    "青椒": ["青椒土豆丝", "虎皮青椒", "青椒炒肉"],
    "黄瓜": ["凉拌黄瓜", "黄瓜炒蛋", "拍黄瓜"],
}

API_BASE = "https://trae-api-cn.mchost.guru/api/ide/v1/text_to_image"
API_SIZE = "landscape_16_9"


def ensure_dirs():
    WIKI_DIR.mkdir(parents=True, exist_ok=True)
    DISHES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"创建/确认目录: {WIKI_DIR}")
    print(f"创建/确认目录: {DISHES_DIR}")


def center_crop_16x9_resize(src_path: Path, dst_path: Path, target_w=1280, target_h=720):
    """读取 src，做 16:9 center crop，resize 到 target_w x target_h，存为 dst。"""
    with Image.open(src_path) as img:
        img = img.convert("RGB")
        w, h = img.size
        target_ratio = target_w / target_h  # 16:9 ≈ 1.7778

        if w / h > target_ratio:
            # 图太宽，裁宽
            new_w = int(h * target_ratio)
            left = (w - new_w) // 2
            box = (left, 0, left + new_w, h)
        else:
            # 图太高，裁高
            new_h = int(w / target_ratio)
            top = (h - new_h) // 2
            box = (0, top, w, top + new_h)

        img = img.crop(box).resize((target_w, target_h), Image.LANCZOS)
        img.save(dst_path, "JPEG", quality=92)


def gen_wiki_images():
    print("\n===== 生成 wiki/ 图片 =====")
    for veg in WIKI_VEGS:
        src_dir = SPLIT_DIR / veg
        dst = WIKI_DIR / f"{veg}.jpg"

        if dst.exists():
            print(f"  [跳过] {dst.name} 已存在")
            continue

        if not src_dir.is_dir():
            print(f"  [警告] 源目录不存在: {src_dir}，跳过")
            continue

        candidates = sorted([
            f for f in src_dir.iterdir()
            if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
        ])
        if not candidates:
            print(f"  [警告] {src_dir} 下无图片，跳过")
            continue

        # 随机挑一张
        chosen = random.choice(candidates)
        try:
            center_crop_16x9_resize(chosen, dst)
            print(f"  [OK]   {dst.name}  <- {chosen.name}")
        except Exception as e:
            print(f"  [错误] {dst.name}: {e}")


def gen_dish_images():
    print("\n===== 生成 dishes/ 图片 =====")
    total = sum(len(dishes) for dishes in DISH_MAPPING.values())
    done = 0

    for veg, dishes in DISH_MAPPING.items():
        for i, dish_name in enumerate(dishes):
            dst = DISHES_DIR / f"{veg}_{i}.jpg"
            done += 1

            if dst.exists():
                print(f"  [{done}/{total} 跳过] {dst.name} 已存在")
                continue

            prompt = f"{dish_name}, chinese home cooking, food photography, bright natural light, professional, realistic, high quality"
            params = urllib.parse.urlencode({
                "prompt": prompt,
                "image_size": API_SIZE,
            })
            url = f"{API_BASE}?{params}"

            print(f"  [{done}/{total}] 下载 {dst.name} ({dish_name}) ...")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw = resp.read()

                # 先直接存成临时 jpg，再用 PIL 处理保证一致尺寸
                tmp = dst.with_suffix(".tmp.jpg")
                tmp.write_bytes(raw)
                center_crop_16x9_resize(tmp, dst)
                tmp.unlink(missing_ok=True)
                print(f"    [OK] {dst.name}")
            except Exception as e:
                print(f"    [错误] {dst.name}: {e}")

            # 给 API 一点间隔，避免触发频率限制
            time.sleep(1)


def list_all_files():
    print("\n===== 生成的文件清单 =====")
    wiki_files = sorted(WIKI_DIR.glob("*.jpg"))
    dishes_files = sorted(DISHES_DIR.glob("*.jpg"))

    print(f"\nwiki/ ({len(wiki_files)} 张):")
    for f in wiki_files:
        try:
            size_kb = f.stat().st_size / 1024
            with Image.open(f) as img:
                print(f"  {f.name:<16s} {img.size[0]}x{img.size[1]}  {size_kb:.0f} KB")
        except Exception:
            print(f"  {f.name}")

    print(f"\ndishes/ ({len(dishes_files)} 张):")
    for f in dishes_files:
        try:
            size_kb = f.stat().st_size / 1024
            with Image.open(f) as img:
                print(f"  {f.name:<20s} {img.size[0]}x{img.size[1]}  {size_kb:.0f} KB")
        except Exception:
            print(f"  {f.name}")


def main():
    ensure_dirs()
    gen_wiki_images()
    gen_dish_images()
    list_all_files()


if __name__ == "__main__":
    main()
