"""v7: 数据整合 - 关键词重标注 + 合并所有高质量数据 + 同义词增强填补缺口"""

import json
import random
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
random.seed(42)

LBS = ["货币", "股市", "外汇", "公司", "国际", "金科", "理财", "其他"]

KEYWORD_RULES = {
    0: ["央行", "降息", "MLF", "SLF", "存款准备金", "货币政策", "逆回购", "利率走廊",
        "加息", "利率", "存款准备金率", "公开市场", "货币政策委员会", "LPR", "PSL",
        "中期借贷", "常备借贷", "再贷款", "再贴现", "基础货币", "货币供应", "宽松",
        "收紧", "信贷", "社融", "M2", "流通中货币"],
    1: ["A股", "沪指", "深指", "创业板", "涨停", "跌停", "板块", "收盘", "开盘",
        "成交量", "北向资金", "沪股通", "大盘", "牛市", "熊市", "反弹", "回调",
        "深成指", "沪深", "科创板", "上证", "个股", "龙头", "涨停板", "跌停板",
        "券商", "概念股", "题材", "盘面", "股指"],
    2: ["人民币", "美元", "欧元", "汇率", "外汇", "离岸", "在岸", "贬值", "升值",
        "货币对", "结售汇", "外汇储备", "国际收支", "中间价", "汇市", "日元",
        "英镑", "澳元", "加元", "瑞郎", "港币"],
    3: ["财报", "净利润", "营收", "业绩", "年报", "季报", "同比增长", "同比下降",
        "发布业绩", "扭亏", "预增", "预减", "分红", "回购", "毛利率", "净利率",
        "营业收入", "归母净利", "盈利", "亏损", "业绩预告", "上市公司", "披露",
        "重组", "并购", "增持", "减持", "大股东"],
    4: ["美联储", "美债", "美股", "欧央行", "日本央行", "国际", "全球", "华尔街",
        "道指", "纳指", "标普", "欧洲", "新兴市场", "贸易战", "关税", "IMF",
        "世界银行", "G20", "亚太", "欧美", "英国央行", "加息", "缩表", "非农",
        "通胀", "CPI", "GDP", "PMI", "OECD"],
    5: ["区块链", "数字货币", "支付", "金融科技", "数字人民币", "AI金融",
        "大数据", "云计算", "人工智能", "科技金融", "FinTech", "第三方支付",
        "移动支付", "刷脸支付", "网贷", "互联网保险", "智能投顾", "量化交易",
        "P2P", "众筹", "虚拟货币", "比特币", "以太坊"],
    6: ["基金净值", "ETF", "混合", "债券", "理财", "保险", "年金", "黄金",
        "基金", "理财产品", "保险产品", "收益率", "保本", "货币基金",
        "指数基金", "定投", "分红险", "万能险", "重疾险", "养老", "QDII",
        "LOF", "公募", "私募", "净值", "申购", "赎回"],
}

# 25组金融同义词
SYNONYMS = {
    "上涨": ["走高", "攀升", "上扬", "上行", "上扬"],
    "下跌": ["走低", "回落", "下滑", "下行", "下挫"],
    "大幅": ["显著", "明显", "较大", "剧烈", "迅猛"],
    "增长": ["增加", "提升", "扩大", "增幅", "增速"],
    "下降": ["减少", "降低", "缩减", "下滑", "走弱"],
    "强劲": ["强势", "旺盛", "活跃", "向好", "坚挺"],
    "疲软": ["低迷", "走弱", "衰退", "萎缩", "不振"],
    "稳定": ["平稳", "稳固", "稳健", "持续", "保持"],
    "推动": ["带动", "促进", "拉动", "驱动", "助推"],
    "导致": ["引发", "造成", "引起", "触发", "诱发"],
    "预期": ["预计", "预测", "展望", "研判", "估计"],
    "影响": ["波及", "冲击", "扰动", "左右", "干扰"],
    "利好": ["积极", "正面", "有利", "友善", "向暖"],
    "利空": ["负面", "不利", "拖累", "承压", "打击"],
    "关注": ["聚焦", "瞩目", "重视", "关切", "留意"],
    "风险": ["隐患", "危机", "挑战", "不确定性", "波动"],
    "机会": ["机遇", "契机", "窗口", "空间", "潜力"],
    "政策": ["措施", "举措", "方针", "调控", "方案"],
    "市场": ["行情", "走势", "态势", "市况", "局面"],
    "投资者": ["资金", "机构", "持仓", "买方", "多头"],
    "突破": ["超越", "刷新", "创新高", "跨过", "冲过"],
    "震荡": ["波动", "起伏", "反复", "调整", "盘整"],
    "反弹": ["回升", "修复", "回暖", "复苏", "企稳"],
    "暴跌": ["狂泻", "跳水", "急挫", "重挫", "崩塌"],
    "飙升": ["暴涨", "狂飙", "猛涨", "急升", "冲高"],
}

def load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

def save_jsonl(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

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

def synonym_augment(text, n_variants=2):
    """对单条文本生成n个同义词替换变体"""
    variants = []
    words = list(text)  # 中文按字符处理
    for _ in range(n_variants):
        new_text = text
        for orig, replacements in SYNONYMS.items():
            if orig in new_text and random.random() < 0.3:
                new_text = new_text.replace(orig, random.choice(replacements), 1)
        if new_text != text and len(new_text) >= 6:
            variants.append(new_text)
    return variants

def main():
    print("=" * 60)
    print("  v7 数据整合: 关键词重标注 + 合并 + 增强")
    print("=" * 60)

    # ---- Step 1: 加载所有高质量原始数据 ----
    print("\n[Step 1] 加载高质量数据源...")

    all_raw = []

    # 1a. v3 splits 中的高质量数据
    for split_name in ["train", "val", "test"]:
        path = ROOT / "data" / "splits" / f"{split_name}.jsonl"
        data = load_jsonl(path)
        QUALITY = {"crawled", "crawled_raw", "crawled_v2", "crawled_keyword",
                    "real_stock_sample", "real_forex_sample", "real_other_sample",
                    "augmented_synonym", "disambig_refined"}
        quality = [r for r in data if r.get("source", "") in QUALITY]
        for r in quality:
            r["orig_split"] = split_name
        all_raw.extend(quality)
        print(f"  v3/{split_name}: {len(quality)} 条 (from {len(data)})")

    # 1b. v7 新浪爬取数据 (batch_crawled_v7.jsonl)
    v7_path = ROOT / "data" / "v2.0" / "raw" / "batch_crawled_v7.jsonl"
    v7_data = load_jsonl(v7_path)
    v7_texts = {r["text"] for r in all_raw}
    v7_new = [r for r in v7_data if r["text"] not in v7_texts]
    print(f"  v7 crawled: {len(v7_new)} 新标题 (from {len(v7_data)})")

    # 1c. 东方财富爬取 (batch_crawled_v7b.jsonl)
    v7b_path = ROOT / "data" / "v2.0" / "raw" / "batch_crawled_v7b.jsonl"
    v7b_data = load_jsonl(v7b_path)
    all_texts = {r["text"] for r in all_raw} | {r["text"] for r in v7_new}
    v7b_new = [r for r in v7b_data if r["text"] not in all_texts]
    print(f"  v7b eastmoney: {len(v7b_new)} 新标题 (from {len(v7b_data)})")

    merged = all_raw + v7_new + v7b_new
    print(f"  合并后总计: {len(merged)} 条")

    # ---- Step 2: 关键词重标注 ----
    print("\n[Step 2] 关键词重标注...")
    relabeled = []
    relabel_stats = Counter()
    no_kw = 0

    for r in merged:
        text = r["text"]
        orig_label = r["label"]
        kw_label = kw_classify(text)
        if kw_label is not None:
            relabeled.append({"text": text, "label": kw_label,
                              "source": f"kw_relabeled_from_{orig_label}",
                              "orig_label": orig_label, "orig_source": r.get("source", "")})
            relabel_stats[(orig_label, kw_label)] += 1
        else:
            no_kw += 1
            relabeled.append({"text": text, "label": orig_label,
                              "source": r.get("source", "unknown")})

    print(f"  有关键词命中: {len(merged) - no_kw} 条")
    print(f"  无关键词命中: {no_kw} 条 (保留原标签)")
    print(f"  重标注矩阵 (原标签→新标签 Top 20):")
    for (old, new), cnt in relabel_stats.most_common(20):
        print(f"    {LBS[old] if isinstance(old,int) else old:6s} → {LBS[new] if isinstance(new,int) else new:6s}: {cnt:4d}")

    # ---- Step 3: 查看分布 ----
    print("\n[Step 3] 当前类别分布:")
    cls_dist = Counter(r["label"] for r in relabeled if isinstance(r["label"], int))
    for k in sorted(cls_dist.keys()):
        print(f"  {k}({LBS[k]:4s}): {cls_dist[k]:4d} 条")

    # ---- Step 4: 同义词增强填补弱势类别 ----
    print("\n[Step 4] 同义词增强弱势类别...")
    TARGET_PER_CLASS = 200
    MIN_PER_CLASS = 40

    # 分出各类别样本
    by_class = {i: [] for i in range(8)}
    for r in relabeled:
        lbl = r["label"]
        if isinstance(lbl, int) and 0 <= lbl <= 7:
            by_class[lbl].append(r)

    augmented = list(relabeled)
    syn_seen = {r["text"] for r in augmented}

    for cls_id in range(8):
        current = len(by_class[cls_id])
        if current >= TARGET_PER_CLASS:
            continue

        needed = TARGET_PER_CLASS - current
        sources = by_class[cls_id]

        aug_count = 0
        for src_item in sources:
            if aug_count >= needed:
                break
            variants = synonym_augment(src_item["text"], n_variants=3)
            for var_text in variants:
                if aug_count >= needed:
                    break
                if var_text in syn_seen:
                    continue
                syn_seen.add(var_text)
                augmented.append({
                    "text": var_text,
                    "label": cls_id,
                    "source": "v7_synonym_aug",
                })
                aug_count += 1

        print(f"  {LBS[cls_id]:4s}: {current} → {current + aug_count} (+{aug_count} 同义词)")

    # ---- Step 5: 去重 ----
    print("\n[Step 5] 去重...")
    uniq = {}
    for r in augmented:
        t = r["text"].strip()
        t = re.sub(r'\s+', ' ', t)
        if len(t) < 6:
            continue
        if t not in uniq:
            uniq[t] = r
    final = list(uniq.values())
    print(f"  去重后: {len(final)} 条 (from {len(augmented)})")

    # ---- Step 6: 重新划分 train/val/test ----
    print("\n[Step 6] 分层划分 train/val/test (70/15/15)...")

    by_cls = {i: [] for i in range(8)}
    for r in final:
        lbl = r["label"]
        if isinstance(lbl, int) and 0 <= lbl <= 7:
            by_cls[lbl].append(r)

    train, val, test = [], [], []
    for cls_id in range(8):
        items = by_cls[cls_id]
        random.shuffle(items)
        n = len(items)
        n_train = int(n * 0.7)
        n_val = int(n * 0.15)
        train.extend(items[:n_train])
        val.extend(items[n_train:n_train + n_val])
        test.extend(items[n_train + n_val:])

    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)

    # ---- Step 7: 保存 ----
    out_dir = ROOT / "data" / "splits_v7"
    save_jsonl(out_dir / "train.jsonl", train)
    save_jsonl(out_dir / "val.jsonl", val)
    save_jsonl(out_dir / "test.jsonl", test)

    print(f"  训练集: {len(train)} 条")
    print(f"  验证集: {len(val)} 条")
    print(f"  测试集: {len(test)} 条")

    for name, data in [("train", train), ("val", val), ("test", test)]:
        cls = Counter(r["label"] for r in data)
        print(f"  {name}: {' '.join(f'{LBS[k]}:{v}' for k,v in sorted(cls.items()))}")

    dist_out = out_dir / "distribution.json"
    save_jsonl(dist_out, [{
        "split": s, "count": len(d),
        "class_dist": {LBS[k]: v for k, v in Counter(r["label"] for r in d).items()},
        "source_dist": dict(Counter(r.get("source", "?") for r in d))
    } for s, d in [("train", train), ("val", val), ("test", test)]])

    print(f"\n  全部保存到: {out_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()
