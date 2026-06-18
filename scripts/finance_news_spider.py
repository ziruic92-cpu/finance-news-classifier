import requests
from bs4 import BeautifulSoup
import json
import time
from datetime import datetime

def crawl_sina_finance():
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}
    
    sections = [
        ("货币政策", "https://finance.sina.com.cn/macroeconomy/"),
        ("股市", "https://finance.sina.com.cn/stock/"),
        ("外汇", "https://finance.sina.com.cn/forex/"),
        ("公司", "https://finance.sina.com.cn/stock/company/"),
        ("国际", "https://finance.sina.com.cn/world/"),
        ("科技", "https://finance.sina.com.cn/tech/"),
        ("理财", "https://finance.sina.com.cn/money/"),
        ("基金", "https://finance.sina.com.cn/fund/"),
        ("银行", "https://finance.sina.com.cn/bank/"),
        ("保险", "https://finance.sina.com.cn/insurance/"),
    ]
    
    news_list = []
    title_set = set()
    
    for section, url in sections:
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            resp.encoding = "utf-8"
            soup = BeautifulSoup(resp.text, "html.parser")
            
            for item in soup.find_all("a", href=True):
                href = item["href"]
                title = item.get_text().strip()
                
                if len(title) > 10 and title not in title_set:
                    if "/doc-" in href or "/article/" in href or "/c/" in href or "finance.sina.com.cn" in href:
                        title_set.add(title)
                        news_list.append({
                            "title": title,
                            "url": href,
                            "section": section,
                            "crawl_time": datetime.now().isoformat()
                        })
            
            sub_pages = [f"{url}index_{i}.shtml" for i in range(2, 5)]
            for sub_url in sub_pages:
                try:
                    resp = requests.get(sub_url, headers=headers, timeout=10)
                    resp.encoding = "utf-8"
                    soup = BeautifulSoup(resp.text, "html.parser")
                    for item in soup.find_all("a", href=True):
                        href = item["href"]
                        title = item.get_text().strip()
                        if len(title) > 10 and title not in title_set:
                            title_set.add(title)
                            news_list.append({
                                "title": title,
                                "url": href,
                                "section": section,
                                "crawl_time": datetime.now().isoformat()
                            })
                except:
                    continue
            
            print(f"爬取 {section}: {len([n for n in news_list if n['section']==section])} 条")
            time.sleep(1)
        except Exception as e:
            print(f"爬取 {section} 失败: {e}")
    
    with open("data/finance_news_crawled.jsonl", "w", encoding="utf-8") as f:
        for news in news_list:
            f.write(json.dumps(news, ensure_ascii=False) + "\n")
    print(f"共爬取 {len(news_list)} 条新闻")

if __name__ == "__main__":
    crawl_sina_finance()