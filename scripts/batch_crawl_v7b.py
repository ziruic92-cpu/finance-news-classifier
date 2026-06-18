"""v7b: 东方财富爬取 + 关键词重标注 - 补充弱势类别"""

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
    "Accept-Language": "zh-CN,zh;q=0.9",
}

KEYWORD_RULES = {
    0: ["央行", "降息", "MLF", "SLF", "存款准备金", "货币政策", "逆回购", "利率走廊",
        "加息", "利率", "存款准备金率", "公开市场", "货币政策委员会", "LPR", "PSL",
        "中期借贷", "常备借贷", "再贷款", "再贴现", "基础货币", "货币供应"],
    1: ["A股", "沪指", "深指", "创业板", "涨停", "跌停", "板块", "收盘", "开盘",
        "成交量", "北向资金", "沪股通", "大盘", "牛市", "熊市", "反弹", "回调",
        "深成指", "沪深", "科创板", "上证", "个股", "龙头"],
    2: ["人民币", "美元", "欧元", "汇率", "外汇", "离岸", "在岸", "贬值", "升值",
        "货币对", "结售汇", "外汇储备", "国际收支", "中间价", "汇市"],
    3: ["财报", "净利润", "营收", "业绩", "年报", "季报", "同比增长", "同比下降",
        "发布业绩", "扭亏", "预增", "预减", "分红", "回购", "毛利率", "净利率",
        "营业收入", "归母净利", "盈利", "亏损", "业绩预告"],
    4: ["美联储", "美债", "美股", "欧央行", "日本央行", "国际", "全球", "华尔街",
        "道指", "纳指", "标普", "欧洲", "新兴市场", "贸易战", "关税", "IMF",
        "世界银行", "G20", "亚太", "欧美", "英国央行", "加息"],
    5: ["区块链", "数字货币", "支付", "金融科技", "数字人民币", "AI金融",
        "大数据", "云计算", "人工智能", "科技金融", "FinTech", "第三方支付",
        "移动支付", "刷脸支付", "网贷", "互联网保险", "智能投顾", "量化交易"],
    6: ["基金净值", "ETF", "混合", "债券", "理财", "保险", "年金", "黄金",
        "基金", "理财产品", "保险产品", "收益率", "保本", "货币基金",
        "指数基金", "定投", "分红险", "万能险", "重疾险"],
}

def kw_classify(text):
    text_lower = text.lower()
    scores = {}
    for label, keywords in KEYWORD_RULES.items():
        score = sum(1 for kw in keywords if kw.lower() in text_lower)
        if score > 0:
            scores[label] = score
    if scores:
        return max(scores, key=scores.get)
    return None

def safe_get(url, timeout=15):
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.encoding = resp.apparent_encoding or "utf-8"
        return resp
    except:
        return None

def crawl_eastmoney(default_label, url, num_pages, seen_titles, source_label):
    results = []
    for page_idx in range(1, num_pages + 1):
        if page_idx == 1:
            p_url = url
        else:
            p_url = f"{url[:-1]}_{page_idx}.html" if url.endswith('/') else f"{url}_{page_idx}.html"

        resp = safe_get(p_url)
        if not resp:
            continue

        soup = BeautifulSoup(resp.text, "html.parser")
        for item in soup.find_all("a", href=True):
            title = item.get_text().strip()
            if len(title) < 10 or len(title) > 120:
                continue
            if title in seen_titles:
                continue

            href = item["href"]
            is_news = any(k in href for k in ["eastmoney.com/a/", "/news/", "/article/",
                                               "/detail/", "cjs", "/doc-", "/c/"])
            if not is_news:
                continue

            kw_label = kw_classify(title)
            label = kw_label if kw_label is not None else default_label

            seen_titles.add(title)
            results.append({
                "text": title,
                "label": label,
                "source": source_label,
                "section": str(default_label),
                "url": href,
                "crawl_time": datetime.now().isoformat(),
            })

        time.sleep(0.5)

    return results

def main():
    print("=" * 60)
    print("  v7b: 东方财富爬取 + 关键词标注")
    print("=" * 60)

    all_data = []
    seen_titles = set()

    # (default_label_int, url, pages, source_label)
    EM_SOURCES = [
        (0, "https://finance.eastmoney.com/a/czqg.html", 15, "crawled_v7b_em"),
        (3, "https://finance.eastmoney.com/a/cgsxw.html", 15, "crawled_v7b_em"),
        (4, "https://global.eastmoney.com/", 10, "crawled_v7b_em"),
        (5, "https://finance.eastmoney.com/a/cjrh.html", 15, "crawled_v7b_em"),
        (0, "https://bank.eastmoney.com/", 10, "crawled_v7b_em"),
        (6, "https://insurance.eastmoney.com/", 10, "crawled_v7b_em"),
        (2, "https://forex.eastmoney.com/", 10, "crawled_v7b_em"),
    ]
    EM_NAMES = ["货币", "股市", "外汇", "公司", "国际", "金科", "理财", "其他"]

    print("\n[东方财富] 爬取弱势类别...")
    for default_label, url, pages, src in EM_SOURCES:
        name = EM_NAMES[default_label]
        results = crawl_eastmoney(default_label, url, pages, seen_titles, src)
        dl = Counter(r["label"] for r in results)
        dl_named = {f"{EM_NAMES.get(k, k)}": v for k, v in dl.items()}
        print(f"  {name:6s} (default={default_label}): {len(results):4d} 条 ({pages}页) → {dl_named}")
        all_data.extend(results)
        time.sleep(1.5)

    print(f"\n{'='*60}")
    print(f"  总计: {len(all_data)} 条")

    cls_dist = Counter(r["label"] for r in all_data)
    for k in sorted(cls_dist.keys()):
        name = EM_NAMES.get(k, str(k))
        print(f"    {k}({name:4s}): {cls_dist[k]:4d} 条")

    out_path = ROOT / "data" / "v2.0" / "raw" / "batch_crawled_v7b.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in all_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"\n  已保存: {out_path}")
    print("=" * 60)

if __name__ == "__main__":
    main()
