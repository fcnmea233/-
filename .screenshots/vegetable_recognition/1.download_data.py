# -*- coding: utf-8 -*-
"""
① 图片采集：按类别批量下载图片

数据源：
    1) 百度图片异步 JSON 接口（首选）
    2) 百度被反爬拦截时，自动切到 Bing 图片异步接口补足数量

运行方式（必须在 vegetable_recognition 目录下执行）：
    python 1.download_data.py                 # 采集全部类别
    python 1.download_data.py 土豆 西兰花 茄子  # 只补采指定类别

输出目录：
    ./vegetable_images/<类别名>/<类别名>_<序号>.jpg

说明：
    百度的 ala / nojc / newReq 参数是 2026-11 实测可用的版本，
    接口随时可能调整；一旦主源整体失效，脚本会自动走 Bing 兜底。
"""

import json
import os
import re
import sys
import time

import requests


class BaseImageSpider:
    """爬虫公共部分：目录准备、会话管理、图片下载、分页循环"""

    def __init__(self, word, base_dir='./vegetable_images', max_pages=8, target=150):
        self.word = word
        self.max_pages = max_pages
        self.target = target          # 目标张数，达到即停止
        self.directory = os.path.join(base_dir, word)
        os.makedirs(self.directory, exist_ok=True)

        # 目录里已有图片时从最大序号继续，避免覆盖上次的成果
        self.i = 1
        for name in os.listdir(self.directory):
            stem, _ = os.path.splitext(name)
            prefix = self.word + '_'
            if stem.startswith(prefix) and stem[len(prefix):].isdigit():
                self.i = max(self.i, int(stem[len(prefix):]) + 1)
        self.downloaded = 0           # 本次实际成功下载数量
        self.cookie_ready = False

        # 不伪造请求头时，服务器会识别出非浏览器请求，返回空数据或验证页
        self.headers = {
            'User-Agent': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                           'AppleWebKit/537.36 (KHTML, like Gecko) '
                           'Chrome/116.0.0.0 Safari/537.36'),
            'Accept-Language': 'zh-CN,zh;q=0.9',
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)

    def reset_session(self):
        """接口偶发返回验证/拦截时，换一个新会话（重新拿 Cookie）再试"""
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        self.cookie_ready = False

    def ensure_cookie(self):
        """子类按需覆盖：先访问搜索页拿 Cookie"""

    @staticmethod
    def fix_image_url(img_url):
        """补全/修正图片链接：缺协议头补 https://，http:// 强制升级为 https://"""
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

    def download_image(self, img_url):
        """下载单张图片，只保存真正的图片内容"""
        save_path = os.path.join(self.directory, f"{self.word}_{self.i}.jpg")
        try:
            response = self.session.get(img_url,
                                        headers={'User-Agent': self.headers['User-Agent']},
                                        stream=True, timeout=10)
            if response.status_code != 200:
                return
            # 链接失效时服务器会返回 HTML 错误页，若不检查会把 HTML 存成 .jpg
            if 'image' not in response.headers.get('Content-Type', ''):
                return
            with open(save_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024):
                    if chunk:
                        f.write(chunk)
            self.i += 1
            self.downloaded += 1
        except Exception:
            # 单张失败不影响整体流程
            return

    def get_image_urls(self, page):
        """子类实现：返回某一页的图片直链列表"""
        raise NotImplementedError

    def run(self, max_pages=None):
        """分页循环爬取，累计到目标张数即停止"""
        pages = max_pages if max_pages is not None else self.max_pages
        for page in range(pages):
            if self.downloaded >= self.target:
                print(f"  已达到目标 {self.target} 张，停止翻页")
                break
            image_urls = self.get_image_urls(page)
            if not image_urls:
                break                       # 被反爬或已无数据
            for img_url in image_urls:
                if self.downloaded >= self.target:
                    break
                self.download_image(img_url)
                time.sleep(0.2)             # 单张间隔，避免触发反爬
            time.sleep(1.2)                 # 翻页间隔
            print(f"  第 {page + 1} 页完成，累计下载 {self.downloaded} 张")


class BaiduImageSpider(BaseImageSpider):
    """百度图片异步 JSON 接口"""

    API_URL = "https://image.baidu.com/search/acjson"

    def __init__(self, word, **kwargs):
        super().__init__(word, **kwargs)
        self.headers['Referer'] = 'https://image.baidu.com/search/index?tn=baiduimage&word='
        self.headers['X-Requested-With'] = 'XMLHttpRequest'
        self.session.headers.update(self.headers)

    def ensure_cookie(self):
        """先访问一次搜索页获取 BAIDUID 等 Cookie

        实测（2026-12）不带 Cookie 直接请求 acjson 会返回
        {"antiFlag":1,"message":"Forbid spider access"}，拿到 0 条数据。
        """
        if self.cookie_ready:
            return
        try:
            self.session.get('https://image.baidu.com/search/index',
                             params={'tn': 'baiduimage', 'word': self.word}, timeout=10)
        except Exception as e:
            print(f"  建立会话失败：{e}")
        self.cookie_ready = True

    def get_image_urls(self, page):
        """请求一页（30 条）并解析出图片直链列表"""
        params = {
            'tn': 'resultjson_com',   # 要求返回 JSON
            'word': self.word,        # 关键词，requests 会自动 URL 编码
            'pn': page * 30,          # 起始偏移量，不是页码
            'rn': 30,                 # 每页条数
            'ala': 0,                 # 新版接口校验标记（实测必需）
            'nojc': 0,                # 新版接口校验标记（实测必需）
            'newReq': 1,              # 声明新请求，缺失会直接返回 antiFlag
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

            # 被反爬拦截时服务端给出 antiFlag / Forbid spider access
            if data.get('antiFlag'):
                print(f"  被反爬拦截：{data.get('message')}（重试 {attempt + 1}/3）")
                self.reset_session()
                time.sleep(1.5)
                continue

            payload = data.get('data') or {}
            # 新版接口 data 是字典，图片在 data['images']；旧版是数组
            if isinstance(payload, dict):
                items = payload.get('images') or []
            elif isinstance(payload, list):
                items = payload
            else:
                items = []

            image_urls = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                # 优先 thumburl：缩略图无防盗链、下载稳定，缩到 128×128 足够
                img_url = (item.get('thumburl') or item.get('objurl')
                           or item.get('hoverURL') or item.get('objURL'))
                fixed_url = self.fix_image_url(img_url)
                if fixed_url:
                    image_urls.append(fixed_url)
            return image_urls

        return []


class BingImageSpider(BaseImageSpider):
    """Bing 图片异步接口（百度被拦截时的兜底数据源）"""

    API_URL = 'https://www.bing.com/images/async'
    PER_PAGE = 35
    ITEM_PATTERN = re.compile(r'm="(\{[^"]+?\})"')

    def __init__(self, word, **kwargs):
        super().__init__(word, **kwargs)
        self.headers['Referer'] = 'https://www.bing.com/images/search'

    def ensure_cookie(self):
        if self.cookie_ready:
            return
        try:
            self.session.get('https://www.bing.com/images/search',
                             params={'q': self.word}, timeout=10)
        except Exception as e:
            print(f"  建立会话失败：{e}")
        self.cookie_ready = True

    def get_image_urls(self, page):
        """返回结果页里的缩略图直链（turl），解析失败时退回 murl"""
        params = {
            'q': self.word,
            'first': page * self.PER_PAGE,
            'count': self.PER_PAGE,
            'mmasync': 1,
            'adlt': 'off',
        }

        for attempt in range(3):
            self.ensure_cookie()
            try:
                response = self.session.get(self.API_URL, params=params, timeout=15)
                response.raise_for_status()
                html = response.text
            except Exception as e:
                print(f"  第 {page + 1} 页请求失败：{e}（重试 {attempt + 1}/3）")
                self.reset_session()
                time.sleep(1.5)
                continue

            raw_items = self.ITEM_PATTERN.findall(html)
            if not raw_items:
                print(f"  第 {page + 1} 页没有解析到条目（重试 {attempt + 1}/3）")
                self.reset_session()
                time.sleep(1.5)
                continue

            image_urls = []
            for raw in raw_items:
                try:
                    meta = json.loads(raw.replace('&quot;', '"'))
                except json.JSONDecodeError:
                    continue
                # turl 是 Bing 自己的缩略图，无防盗链；murl 可能是一组逗号分隔的原始大图
                img_url = meta.get('turl') or (meta.get('murl') or '').split(',')[0]
                fixed_url = self.fix_image_url(img_url)
                if fixed_url:
                    image_urls.append(fixed_url)
            return image_urls

        return []


def crawl(word, target=150):
    """先走百度，数量不够再用 Bing 补足"""
    spider = BaiduImageSpider(word, base_dir='./vegetable_images',
                              max_pages=8, target=target)
    spider.run()

    if spider.downloaded < target:
        need = target - spider.downloaded
        print(f"  百度源只拿到 {spider.downloaded} 张，切到 Bing 补 {need} 张...")
        bing = BingImageSpider(word, base_dir='./vegetable_images',
                               max_pages=max(4, need // 30 + 2), target=need)
        bing.i = spider.i               # 序号接着往下排，不覆盖已有文件
        bing.downloaded = 0
        bing.run()
        return spider.downloaded + bing.downloaded
    return spider.downloaded


def main():
    # 默认全部类别；也可以在命令行只指定要补爬的类别，例如：
    #   python 1.download_data.py 土豆 西兰花 茄子
    vegetables = sys.argv[1:] or ['番茄', '黄瓜', '胡萝卜', '青椒', '手机',
                                  '土豆', '西兰花', '茄子']
    for vegetable in vegetables:
        print(f"开始爬取「{vegetable}」图片...")
        total = crawl(vegetable)
        print(f"「{vegetable}」爬取完成，本次共下载 {total} 张图片\n")

    print("所有蔬菜图片爬取完成！图片保存在 ./vegetable_images/ 目录下")


if __name__ == '__main__':
    main()
