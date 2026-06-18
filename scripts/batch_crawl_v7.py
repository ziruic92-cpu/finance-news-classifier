"""v7: 大规模爬取高质量金融新闻 - 重点补充弱势类别(货币/公司/国际/金科/其他)"""

import requests
from bs4 import BeautifulSoup
import json
import time
import re
from datetime import datetime
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

# Section -> class_id (我们的8分类)
SECTION_TO_CLASS = {
    "宏观": 0, "银行": 0, "央行": 0,
    "股市": 1, "股票": 1,
    "外汇": 2,
    "公司": 3, "公司业绩": 3,
    "国际": 4, "全球": 4,
    "科技": 5, "金融科技": 5, "互联网": 5,
    "理财": 6, "基金": 6, "保险": 6,
    "其他": 7,
}

# 弱势类别频道配置 (每频道爬取页数较多)
WEAK_CHANNELS = [
    # 货币政策(0) - 每类目标200条
    ("宏观", "https://finance.sina.com.cn/macroeconomy/", 15),
    ("银行", "https://finance.sina.com.cn/bank/", 15),
    ("货币政策", "https://finance.sina.com.cn/china/macro/", 15),
    # 公司业绩(3) - 每类目标200条
    ("公司", "https://finance.sina.com.cn/stock/company/", 15),
    ("公司业绩", "https://finance.sina.com.cn/company/", 15),
    # 国际金融(4) - 每类目标200条
    ("国际", "https://finance.sina.com.cn/world/", 15),
    ("全球", "https://finance.sina.com.cn/global/", 15),
    # 金融科技(5) - 每类目标200条
    ("科技", "https://finance.sina.com.cn/tech/", 15),
    ("互联网", "https://finance.sina.com.cn/tech/internet/", 10),
    # 其他(7) - 每类目标100条
    ("保险", "https://finance.sina.com.cn/insurance/", 10),
    ("其他", "https://finance.sina.com.cn/", 10),
]

# 强势类别频道 (补充即可)
STRONG_CHANNELS = [
    ("股市", "https://finance.sina.com.cn/stock/", 5),
    ("外汇", "https://finance.sina.com.cn/forex/", 5),
    ("理财", "https://finance.sina.com.cn/money/", 5),
    ("基金", "https://finance.sina.com.cn/fund/", 5),
]

def safe_get(url, timeout=15):
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.encoding = resp.apparent_encoding or "utf-8"
        return resp
    except:
        return None

def crawl_channel(section, base_url, num_pages, seen_titles, source_label):
    """爬取单个频道及子页面"""
    results = []

    for page_idx in range(num_pages):
        if page_idx == 0:
            url = base_url
        else:
            url = f"{base_url}index_{page_idx}.shtml"

        resp = safe_get(url)
        if not resp:
            continue

        soup = BeautifulSoup(resp.text, "html.parser")
        for item in soup.find_all("a", href=True):
            href = item["href"]
            title = item.get_text().strip()

            if len(title) < 10 or len(title) > 120:
                continue
            if title in seen_titles:
                continue

            is_news = ("/doc-" in href or "/article/" in href or
                       "/c/" in href or "finance.sina.com.cn" in href or
                       "news.sina.com.cn" in href)
            if not is_news:
                continue

            label = SECTION_TO_CLASS.get(section, 7)
            seen_titles.add(title)
            results.append({
                "text": title,
                "label": label,
                "source": source_label,
                "section": section,
                "url": href,
                "crawl_time": datetime.now().isoformat(),
            })

        time.sleep(0.5)

    return results

def main():
    print("=" * 60)
    print("  v7 大规模爬取 - 重点补充弱势类别")
    print("=" * 60)

    all_data = []
    seen_titles = set()

    # 第一阶段: 弱势类别频道
    print("\n[阶段1] 爬取弱势类别频道...")
    for section, url, pages in WEAK_CHANNELS:
        results = crawl_channel(section, url, pages, seen_titles,
                                source_label=f"crawled_v7_w{section}")
        cid = SECTION_TO_CLASS.get(section, 7)
        print(f"  {section:6s} (label={cid}): {len(results)} 条 ({pages}页)")

        # 统计新条数的类别分布
        cls_count = Counter(r["label"] for r in results)
        all_data.extend(results)
        time.sleep(1)

    # 第二阶段: 强势类别频道
    print("\n[阶段2] 补充强势类别频道...")
    for section, url, pages in STRONG_CHANNELS:
        results = crawl_channel(section, url, pages, seen_titles,
                                source_label=f"crawled_v7_s{section}")
        cid = SECTION_TO_CLASS.get(section, 7)
        print(f"  {section:6s} (label={cid}): {len(results)} 条 ({pages}页)")
        all_data.extend(results)
        time.sleep(1)

    # 统计
    print(f"\n{'='*60}")
    print(f"  总计爬取: {len(all_data)} 条")
    cls_dist = Counter(r["label"] for r in all_data)
    lbs = ["货币", "股市", "外汇", "公司", "国际", "金科", "理财", "其他"]
    for k in sorted(cls_dist.keys()):
        print(f"    {k}({lbs[k]:4s}): {cls_dist[k]:4d} 条")
    src_dist = Counter(r["source"] for r in all_data)
    print(f"  来源: {dict(src_dist)}")

    # 保存
    out_path = ROOT / "data" / "v2.0" / "raw" / "batch_crawled_v7.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in all_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"\n  已保存到: {out_path}")
    print("=" * 60)

if __name__ == "__main__":
    main()
