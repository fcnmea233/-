# -*- coding: utf-8 -*-
"""
单类别爬虫（仅番茄），供快速试爬 / 单独调试用

运行方式：
    python single_data_download.py

与 1.download_data.py 的区别：
    只爬「番茄」一类；页数 max_pages=10；不包含数据集划分（已注释）。
"""

import os
import time

import requests


class BaiduImageSpider:
    """单类别百度图片爬虫"""

    API_URL = "https://image.baidu.com/search/acjson"

    def __init__(self, word, base_dir='./vegetable_images', max_pages=10):
        self.word = word
        self.max_pages = max_pages
        self.directory = os.path.join(base_dir, word)
        os.makedirs(self.directory, exist_ok=True)
        self.i = 1
        self.downloaded = 0
        self.cookie_ready = False
        self.headers = {
            'User-Agent': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                           'AppleWebKit/537.36 (KHTML, like Gecko) '
                           'Chrome/116.0.0.0 Safari/537.36'),
            'Referer': 'https://image.baidu.com/search/index?tn=baiduimage&word=',
            'X-Requested-With': 'XMLHttpRequest',
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)

    def reset_session(self):
        """接口偶发返回 antiFlag 时，换新会话（重新拿 Cookie）再试"""
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        self.cookie_ready = False

    def ensure_cookie(self):
        """先访问搜索页拿 BAIDUID，否则 acjson 会返回 Forbid spider access"""
        if self.cookie_ready:
            return
        try:
            self.session.get('https://image.baidu.com/search/index',
                             params={'tn': 'baiduimage', 'word': self.word}, timeout=10)
        except Exception as e:
            print(f"  建立会话失败：{e}")
        self.cookie_ready = True

    @staticmethod
    def fix_image_url(img_url):
        if not img_url or not isinstance(img_url, str):
            return ''
        img_url = img_url.strip()
        if img_url.startswith('//'):
            return 'https:' + img_url
        if img_url.startswith('http://'):
            return 'https://' + img_url[len('http://'):]
        if not img_url.lower().startswith('http'):
            return 'https://' + img_url
        return img_url

    def get_image_urls(self, page):
        params = {
            'tn': 'resultjson_com',
            'word': self.word,
            'pn': page * 30,
            'rn': 30,
            'ala': 0,
            'nojc': 0,
            'newReq': 1,
        }

        for attempt in range(3):
            self.ensure_cookie()
            try:
                response = self.session.get(self.API_URL, params=params, timeout=10)
                response.raise_for_status()
                data = response.json()
            except Exception as e:
                print(f"  第 {page + 1} 页请求失败：{e}（重试 {attempt + 1}/3）")
                self.reset_session()
                time.sleep(1.5)
                continue

            if data.get('antiFlag'):
                print(f"  被反爬拦截：{data.get('message')}（重试 {attempt + 1}/3）")
                self.reset_session()
                time.sleep(1.5)
                continue

            payload = data.get('data') or {}
            items = payload.get('images') or [] if isinstance(payload, dict) else payload

            image_urls = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                img_url = (item.get('thumburl') or item.get('objurl')
                           or item.get('hoverURL') or item.get('objURL'))
                fixed_url = self.fix_image_url(img_url)
                if fixed_url:
                    image_urls.append(fixed_url)
            return image_urls

        return []

    def download_image(self, img_url):
        save_path = os.path.join(self.directory, f"{self.word}_{self.i}.jpg")
        try:
            response = self.session.get(img_url,
                                        headers={'User-Agent': self.headers['User-Agent']},
                                        stream=True, timeout=10)
            if response.status_code != 200:
                return
            if 'image' not in response.headers.get('Content-Type', ''):
                return
            with open(save_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024):
                    if chunk:
                        f.write(chunk)
            self.i += 1
            self.downloaded += 1
        except Exception:
            return

    def run(self):
        for page in range(self.max_pages):
            image_urls = self.get_image_urls(page)
            if not image_urls:
                break
            for img_url in image_urls:
                self.download_image(img_url)
                time.sleep(0.3)
            time.sleep(1.5)
            print(f"  第 {page + 1} 页完成，累计下载 {self.downloaded} 张")


def main():
    spider = BaiduImageSpider('番茄', base_dir='./vegetable_images', max_pages=10)
    spider.run()
    print(f"「番茄」爬取完成，共下载 {spider.downloaded} 张图片")
    print(f"保存路径：{os.path.abspath(spider.directory)}")

    # 数据集划分已独立为 2.split_data.py
    # from 2.split_data import main as split_main
    # split_main()


if __name__ == '__main__':
    main()
