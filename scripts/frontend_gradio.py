import os
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
HF_CACHE_PATH = os.path.join(ROOT_DIR, "..", "hf_cache")
os.environ["HF_HOME"] = HF_CACHE_PATH
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

import gradio as gr
import torch
from transformers import BertTokenizer
import joblib
import time
import requests
from bs4 import BeautifulSoup
import sys
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import BertTfidfLRCalibratedEnsemble

def load_model():
    print("Loading model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(ROOT / "data" / "label_map.json", "r", encoding="utf-8") as f:
        label_map = json.load(f)
    num_classes = len(label_map)

    print("Loading TF-IDF+LR components...")
    vec = joblib.load(ROOT / "artifacts" / "bert_fusion" / "tfidf_vectorizer_lr.joblib")
    lr_clf = joblib.load(ROOT / "artifacts" / "bert_fusion" / "logistic_regression.joblib")

    print("Loading model checkpoint...")
    ckpt_path = ROOT / "artifacts" / "bert_fusion" / "bert_fusion_best.pt"
    checkpoint = torch.load(ckpt_path, map_location=device)

    print("Initializing BERT + TF-IDF+LR calibrated ensemble...")
    model = BertTfidfLRCalibratedEnsemble(
        num_classes=num_classes,
        bert_model_name=checkpoint.get("bert_model", "bert-base-chinese"),
        freeze_bert_layers=checkpoint.get("freeze_bert_layers", 10),
    )
    model.set_tfidf_lr(vec, lr_clf)

    print("Loading model state...")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print("Loading Tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(checkpoint.get("bert_model", "bert-base-chinese"))

    bert_weight = float(torch.sigmoid(model.logit_temperature).item())
    print(f"Model loaded! BERT weight={bert_weight:.3f}")
    return model, tokenizer, vec, label_map, device

model, tokenizer, vec, label_map, device = load_model()

def get_sample_news():
    return [
        {"title": "央行宣布下调存款准备金率0.5个百分点", "section": "货币政策"},
        {"title": "央行开展1000亿元MLF操作 利率维持不变", "section": "货币政策"},
        {"title": "中国人民银行宣布下调金融机构存款准备金率", "section": "货币政策"},
        {"title": "A股高开低走 沪指跌0.5%", "section": "股市"},
        {"title": "新能源板块领涨 宁德时代涨5%", "section": "股市"},
        {"title": "三大指数集体高开 沪指涨0.3%", "section": "股市"},
        {"title": "创业板指跌1.5% 两市成交额不足7000亿", "section": "股市"},
        {"title": "人民币汇率突破7.2关口", "section": "外汇"},
        {"title": "人民币对美元汇率中间价上调120个基点", "section": "外汇"},
        {"title": "美元指数走强 人民币汇率承压", "section": "外汇"},
        {"title": "腾讯发布Q4财报 净利润增长20%", "section": "公司业绩"},
        {"title": "阿里巴巴公布季度财报 营收超预期", "section": "公司业绩"},
        {"title": "美团Q3净利润同比增长150%", "section": "公司业绩"},
        {"title": "美联储宣布维持利率不变", "section": "国际金融"},
        {"title": "欧洲央行宣布加息25个基点", "section": "国际金融"},
        {"title": "日本央行维持宽松货币政策", "section": "国际金融"},
        {"title": "数字人民币试点扩大至15个省市", "section": "金融科技"},
        {"title": "比特币突破6万美元关口", "section": "金融科技"},
        {"title": "央行数字货币研究所发布最新研究报告", "section": "金融科技"},
        {"title": "基金收益率创年内新高", "section": "理财保险"},
        {"title": "保险行业保费收入同比增长10%", "section": "理财保险"},
        {"title": "银行理财产品收益率持续回升", "section": "理财保险"},
        {"title": "黄金价格突破2000美元", "section": "外汇"},
        {"title": "原油价格上涨 国际油价突破80美元", "section": "国际金融"},
    ]

def crawl_news():
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}
        news_list = []
        sections = [
            ("股市", "https://finance.sina.com.cn/stock/"),
            ("外汇", "https://finance.sina.com.cn/forex/"),
            ("理财", "https://finance.sina.com.cn/money/"),
            ("公司", "https://finance.sina.com.cn/company/"),
            ("宏观", "https://finance.sina.com.cn/macro/"),
            ("基金", "https://finance.sina.com.cn/fund/"),
        ]
        for section, url in sections:
            try:
                time.sleep(1)
                resp = requests.get(url, headers=headers, timeout=10)
                resp.encoding = "utf-8"
                soup = BeautifulSoup(resp.text, "html.parser")
                for item in soup.find_all("a", href=True):
                    title = item.get_text().strip()
                    if len(title) > 10 and ("/article/" in item["href"] or "/doc-" in item["href"]):
                        news_list.append({"title": title, "section": section, "url": item["href"]})
                        if len(news_list) >= 30:
                            break
                if len(news_list) >= 30:
                    break
            except Exception as e:
                print(f"Crawl {section} failed: {e}")
                continue
        if len(news_list) == 0:
            raise Exception("No news crawled")
        return news_list[:30]
    except Exception as e:
        print(f"Crawler failed, using sample data: {e}")
        return get_sample_news()

def classify(text):
    start = time.time()
    inputs = tokenizer(text, truncation=True, max_length=64, padding="max_length", return_tensors="pt")

    with torch.no_grad():
        output = model(inputs["input_ids"].to(device), inputs["attention_mask"].to(device), [text])
        logits = output["logits"]
        probs = torch.softmax(logits, dim=-1)
        pred = logits.argmax(dim=-1).item()

    elapsed = time.time() - start
    confidence = probs[0][pred].item()
    label = label_map[str(pred)]

    return label, confidence, elapsed * 1000

def crawl_and_classify():
    news_list = crawl_news()
    results = []
    for news in news_list:
        label, confidence, elapsed = classify(news["title"])
        results.append({"title": news["title"], "predicted": label, "actual": news["section"], "confidence": confidence, "time_ms": elapsed})
    return results

def format_results(results):
    if not results:
        return "No news data"
    output = ""
    correct = 0
    for i, r in enumerate(results):
        match = "OK" if r["predicted"] == r["actual"] else "FAIL"
        if match == "OK":
            correct += 1
        output += f"{i+1}. {r['title']}\n   Prediction: {r['predicted']} | Actual: {r['actual']} {match}\n   Confidence: {r['confidence']*100:.1f}% | Time: {r['time_ms']:.1f}ms\n\n"
    accuracy = correct / len(results) * 100
    output += f"---\nAccuracy: {accuracy:.1f}% ({correct}/{len(results)})\n"
    return output

with gr.Blocks(title="金融新闻分类系统") as demo:
    gr.Markdown("# 金融新闻分类系统")
    with gr.Tab("单条分类"):
        gr.Markdown("输入金融新闻标题，系统将自动分类")
        with gr.Row():
            with gr.Column(scale=2):
                input_text = gr.Textbox(label="新闻标题", placeholder="请输入金融新闻标题...", lines=2)
                classify_btn = gr.Button("开始分类", variant="primary")
            with gr.Column(scale=1):
                output_label = gr.Textbox(label="分类结果", interactive=False)
                output_confidence = gr.Textbox(label="置信度", interactive=False)
                output_time = gr.Textbox(label="耗时", interactive=False)
        def single_classify(text):
            label, confidence, elapsed = classify(text)
            return f"分类结果: {label}", f"置信度: {confidence*100:.2f}%", f"耗时: {elapsed:.2f}ms"
        classify_btn.click(fn=single_classify, inputs=input_text, outputs=[output_label, output_confidence, output_time])
    with gr.Tab("实时爬虫"):
        gr.Markdown("实时爬取新浪财经新闻并自动分类")
        crawl_btn = gr.Button("爬取新闻并分类", variant="primary")
        crawl_output = gr.Textbox(label="爬取结果", lines=15, interactive=False)
        def run_crawl():
            results = crawl_and_classify()
            return format_results(results)
        crawl_btn.click(fn=run_crawl, outputs=crawl_output)
    gr.Markdown("### 支持类别")
    gr.Markdown("货币政策 | 股市 | 外汇 | 公司业绩 | 国际金融 | 金融科技 | 理财保险 | 其他")

demo.launch(server_name="127.0.0.1", server_port=7861, share=False)