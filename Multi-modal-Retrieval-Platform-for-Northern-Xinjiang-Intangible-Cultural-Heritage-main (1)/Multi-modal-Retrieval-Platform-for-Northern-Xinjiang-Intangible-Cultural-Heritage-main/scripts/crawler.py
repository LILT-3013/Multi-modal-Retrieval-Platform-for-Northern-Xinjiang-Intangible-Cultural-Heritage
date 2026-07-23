"""
北疆非遗多模态检索平台 - 数据集爬取脚本

功能：
1. 从公开非遗网站爬取图片和文本数据
2. 支持中国非物质文化遗产网、内蒙古非遗保护中心等多个数据源
3. 自动下载图片并保存到指定目录
4. 生成符合项目格式的JSON数据文件

使用方法：
python scripts/crawler.py --output data/crawled_data
"""

import os
import json
import time
import argparse
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from PIL import Image
from io import BytesIO


class HeritageCrawler:
    """非遗数据爬取器"""

    def __init__(self, output_dir='data/crawled_data'):
        self.output_dir = output_dir
        self.image_dir = os.path.join(output_dir, 'images')
        self.data_file = os.path.join(output_dir, 'heritage_data.json')
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        self.crawled_data = []
        self.visited_urls = set()

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.image_dir, exist_ok=True)

    def download_image(self, url, save_name):
        """下载图片并保存"""
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()

            img = Image.open(BytesIO(response.content))
            img = img.convert('RGB')

            save_path = os.path.join(self.image_dir, save_name)
            img.save(save_path, 'JPEG', quality=90)
            return save_name
        except Exception as e:
            print(f"[错误] 下载图片失败 {url}: {e}")
            return None

    def crawl_imnh_heritage(self):
        """爬取内蒙古非物质文化遗产保护中心网站"""
        print("[爬虫] 开始爬取内蒙古非物质文化遗产保护中心网站...")

        base_url = "http://www.nmgfy.gov.cn"
        category_urls = [
            "/fyzl/ccms/",    # 传统美术
            "/fyzl/ccjy/",    # 传统技艺
            "/fyzl/ccyy/",    # 传统音乐
            "/fyzl/ccxj/",    # 传统戏剧
            "/fyzl/qy/",      # 曲艺
            "/fyzl/mj/",      # 民间文学
            "/fyzl/ccwd/",    # 传统舞蹈
            "/fyzl/ccyy/",    # 传统医药
            "/fyzl/ms/",      # 民俗
        ]

        for cat_url in category_urls:
            full_url = urljoin(base_url, cat_url)
            try:
                response = self.session.get(full_url, timeout=30)
                response.encoding = 'utf-8'
                soup = BeautifulSoup(response.text, 'html.parser')

                items = soup.find_all('a', href=True)
                for item in items:
                    href = item['href']
                    if not href.startswith('http'):
                        href = urljoin(base_url, href)

                    if href in self.visited_urls:
                        continue
                    self.visited_urls.add(href)

                    if '/fyzl/' in href and 'detail' in href.lower():
                        self._crawl_detail_page(href)

            except Exception as e:
                print(f"[错误] 爬取分类页失败 {full_url}: {e}")

    def _crawl_detail_page(self, url):
        """爬取详情页"""
        try:
            response = self.session.get(url, timeout=30)
            response.encoding = 'utf-8'
            soup = BeautifulSoup(response.text, 'html.parser')

            title_tag = soup.find('h1') or soup.find('title')
            name = title_tag.get_text(strip=True) if title_tag else ''

            content_div = soup.find('div', class_='content') or soup.find('div', class_='article')
            description = ''
            if content_div:
                description = content_div.get_text(strip=True)[:2000]

            images = []
            img_tags = soup.find_all('img', src=True)
            for i, img_tag in enumerate(img_tags):
                img_url = img_tag['src']
                if not img_url.startswith('http'):
                    img_url = urljoin(url, img_url)

                if not (img_url.endswith('.jpg') or img_url.endswith('.png') or img_url.endswith('.jpeg')):
                    continue

                save_name = f"{hash(url) % 100000}_{i}.jpg"
                saved_name = self.download_image(img_url, save_name)
                if saved_name:
                    images.append(saved_name)

            if name and (description or images):
                data = {
                    'name': name,
                    'category': '',
                    'craft': '',
                    'region': '内蒙古',
                    'material': '',
                    'description': description,
                    'inheritor': '',
                    'image_filename': images[0] if images else '',
                    'source_url': url,
                }
                self.crawled_data.append(data)
                print(f"[成功] 爬取: {name}")

            time.sleep(1)

        except Exception as e:
            print(f"[错误] 爬取详情页失败 {url}: {e}")

    def crawl_china_heritage(self):
        """爬取中国非物质文化遗产网"""
        print("[爬虫] 开始爬取中国非物质文化遗产网...")

        base_url = "https://www.ihchina.cn"
        search_url = "https://www.ihchina.cn/collections/item_list.php?page=1"

        try:
            response = self.session.get(search_url, timeout=30)
            response.encoding = 'utf-8'
            soup = BeautifulSoup(response.text, 'html.parser')

            items = soup.find_all('div', class_='item')
            for item in items:
                link_tag = item.find('a', href=True)
                if not link_tag:
                    continue

                href = link_tag['href']
                if not href.startswith('http'):
                    href = urljoin(base_url, href)

                if href in self.visited_urls:
                    continue
                self.visited_urls.add(href)

                self._crawl_china_detail(href)

        except Exception as e:
            print(f"[错误] 爬取中国非遗网失败: {e}")

    def _crawl_china_detail(self, url):
        """爬取中国非遗网详情页"""
        try:
            response = self.session.get(url, timeout=30)
            response.encoding = 'utf-8'
            soup = BeautifulSoup(response.text, 'html.parser')

            title_tag = soup.find('h1')
            name = title_tag.get_text(strip=True) if title_tag else ''

            info_table = soup.find('table', class_='info')
            category = ''
            region = ''
            inheritor = ''

            if info_table:
                rows = info_table.find_all('tr')
                for row in rows:
                    cells = row.find_all('td')
                    if len(cells) >= 2:
                        label = cells[0].get_text(strip=True)
                        value = cells[1].get_text(strip=True)
                        if '类别' in label:
                            category = value
                        elif '地区' in label or '所属' in label:
                            region = value
                        elif '传承人' in label:
                            inheritor = value

            content_div = soup.find('div', class_='detail-content')
            description = ''
            if content_div:
                description = content_div.get_text(strip=True)[:2000]

            images = []
            img_tags = soup.find_all('img', src=True)
            for i, img_tag in enumerate(img_tags):
                img_url = img_tag['src']
                if not img_url.startswith('http'):
                    img_url = urljoin(url, img_url)

                if not (img_url.endswith('.jpg') or img_url.endswith('.png')):
                    continue

                save_name = f"china_{hash(url) % 100000}_{i}.jpg"
                saved_name = self.download_image(img_url, save_name)
                if saved_name:
                    images.append(saved_name)

            if name and (description or images):
                data = {
                    'name': name,
                    'category': category,
                    'craft': '',
                    'region': region,
                    'material': '',
                    'description': description,
                    'inheritor': inheritor,
                    'image_filename': images[0] if images else '',
                    'source_url': url,
                }
                self.crawled_data.append(data)
                print(f"[成功] 爬取: {name}")

            time.sleep(1)

        except Exception as e:
            print(f"[错误] 爬取中国非遗网详情页失败 {url}: {e}")

    def crawl_wikipedia(self):
        """爬取维基百科非遗相关条目"""
        print("[爬虫] 开始爬取维基百科非遗条目...")

        base_url = "https://zh.wikipedia.org"
        pages = [
            "/wiki/%E5%86%85%E8%92%99%E5%8F%A4%E9%81%97%E4%BA%BA%E6%96%87%E5%8C%96%E9%81%97%E4%BA%A7",
            "/wiki/%E5%86%85%E8%92%99%E5%8F%A4%E9%9B%86%E6%97%8F%E9%9D%9E%E7%89%A9%E8%B4%A8%E6%96%87%E5%8C%96%E9%81%97%E4%BA%A7",
        ]

        for page in pages:
            full_url = urljoin(base_url, page)
            if full_url in self.visited_urls:
                continue
            self.visited_urls.add(full_url)

            try:
                response = self.session.get(full_url, timeout=30)
                response.encoding = 'utf-8'
                soup = BeautifulSoup(response.text, 'html.parser')

                title_tag = soup.find('h1', id='firstHeading')
                name = title_tag.get_text(strip=True) if title_tag else ''

                content_div = soup.find('div', class_='mw-parser-output')
                description = ''
                if content_div:
                    paragraphs = content_div.find_all('p')
                    for p in paragraphs[:5]:
                        description += p.get_text(strip=True) + ' '
                    description = description[:2000]

                images = []
                img_tags = soup.find_all('img', src=True)
                for i, img_tag in enumerate(img_tags):
                    img_url = img_tag['src']
                    if not img_url.startswith('http'):
                        img_url = 'https:' + img_url

                    if 'thumb' not in img_url:
                        continue

                    save_name = f"wiki_{hash(full_url) % 100000}_{i}.jpg"
                    saved_name = self.download_image(img_url, save_name)
                    if saved_name:
                        images.append(saved_name)

                if name and (description or images):
                    data = {
                        'name': name,
                        'category': '',
                        'craft': '',
                        'region': '内蒙古',
                        'material': '',
                        'description': description,
                        'inheritor': '',
                        'image_filename': images[0] if images else '',
                        'source_url': full_url,
                    }
                    self.crawled_data.append(data)
                    print(f"[成功] 爬取: {name}")

            except Exception as e:
                print(f"[错误] 爬取维基百科失败 {full_url}: {e}")

    def save_data(self):
        """保存爬取的数据"""
        with open(self.data_file, 'w', encoding='utf-8') as f:
            json.dump(self.crawled_data, f, ensure_ascii=False, indent=2)

        print(f"\n[完成] 共爬取 {len(self.crawled_data)} 条数据")
        print(f"[完成] 数据文件: {self.data_file}")
        print(f"[完成] 图片目录: {self.image_dir}")

    def run(self):
        """运行爬虫"""
        print("[爬虫] 开始爬取非遗数据...")
        print("=" * 50)

        self.crawl_imnh_heritage()
        self.crawl_china_heritage()
        self.crawl_wikipedia()

        self.save_data()


def main():
    parser = argparse.ArgumentParser(description='北疆非遗数据集爬取脚本')
    parser.add_argument('--output', type=str, default='data/crawled_data',
                        help='输出目录（默认: data/crawled_data）')
    args = parser.parse_args()

    crawler = HeritageCrawler(output_dir=args.output)
    crawler.run()


if __name__ == '__main__':
    main()